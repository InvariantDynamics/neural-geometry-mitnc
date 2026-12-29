from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS
from neural_geometry.oster_object_model_contract import build_oster_object_model_contract, validate_oster_object_model_contract, validate_oster_record
from neural_geometry.oster_synthetic_partial_geography_benchmark import (
    dict_value,
    edge,
    graph_fingerprint,
    list_value,
    raw_payload_policy,
    score_margin,
)
from neural_geometry.signature_fidelity_surrogate_comparison import walk_for_prohibited_keys
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


OSTER_RECONSTRUCTION_LADDER_SCHEMA_VERSION = "sno.oster_synthetic_reconstruction_ladder.v0"
OSTER_RECONSTRUCTION_LADDER_EVIDENCE_CLASS = "OSTER_SYNTHETIC_RECONSTRUCTION_LADDER"
OSTER_RECONSTRUCTION_LADDER_CLAIM_CLASSIFICATION = "oster_synthetic_reconstruction_ladder_not_research_evidence"
OSTER_RECONSTRUCTION_LADDER_VALIDATION_SCHEMA_VERSION = "sno.oster_synthetic_reconstruction_ladder_validation.v0"
OSTER_RECONSTRUCTION_LADDER_VALIDATION_EVIDENCE_CLASS = "OSTER_SYNTHETIC_RECONSTRUCTION_LADDER_VALIDATION"
OSTER_RECONSTRUCTION_LADDER_VALIDATION_CLAIM_CLASSIFICATION = "oster_synthetic_reconstruction_ladder_validation_not_research_evidence"

REQUIRED_FIXTURES = ["pure_cycle", "line_with_gap", "tree_with_missing_leaf", "cycle_with_two_branches"]


def edge_strings(edges: set[tuple[str, str]]) -> list[str]:
    return [f"{left}--{right}" for left, right in sorted(edges)]


def cycle_edges(prefix: str, count: int) -> set[tuple[str, str]]:
    nodes = [f"{prefix}{index}" for index in range(count)]
    return {edge(nodes[index], nodes[(index + 1) % count]) for index in range(count)}


def path_edges(prefix: str, count: int) -> set[tuple[str, str]]:
    return {edge(f"{prefix}{index}", f"{prefix}{index + 1}") for index in range(count - 1)}


def fixture_specs() -> dict[str, dict[str, Any]]:
    pure_cycle = cycle_edges("c", 6)
    line_path = path_edges("l", 6)
    tree = {edge("t0", "t1"), edge("t0", "t2"), edge("t1", "t3"), edge("t1", "t4"), edge("t2", "t5")}
    cycle_two_branch = cycle_edges("b", 8) | {edge("b2", "x0"), edge("b5", "x1")}
    return {
        "pure_cycle": {
            "expected_candidate_geometry_id": "pure_cycle",
            "hidden_edges": pure_cycle,
            "observed_edges": pure_cycle - {edge("c2", "c3")},
            "heldout_edges": {edge("c2", "c3")},
            "destructive_observed_edges": {edge("c0", "c1"), edge("c1", "c2")},
            "candidates": {
                "pure_cycle": pure_cycle,
                "line": pure_cycle - {edge("c5", "c0")},
                "cycle_with_tail": pure_cycle | {edge("c3", "tail0")},
                "tree": path_edges("c", 6),
                "grid_fragment": {edge("c0", "c1"), edge("c1", "c2"), edge("c2", "c3"), edge("c0", "c4"), edge("c4", "c5")},
            },
        },
        "line_with_gap": {
            "expected_candidate_geometry_id": "line",
            "hidden_edges": line_path,
            "observed_edges": line_path - {edge("l2", "l3")},
            "heldout_edges": {edge("l2", "l3")},
            "destructive_observed_edges": {edge("l0", "l1"), edge("l1", "l2")},
            "candidates": {
                "line": line_path,
                "pure_cycle": line_path | {edge("l5", "l0")},
                "tree": {edge("l0", "l1"), edge("l1", "l2"), edge("l1", "l3"), edge("l3", "l4"), edge("l3", "l5")},
                "cycle_with_one_branch": line_path | {edge("l5", "l0"), edge("l2", "branch0")},
                "grid_fragment": {edge("l0", "l1"), edge("l1", "l2"), edge("l0", "l3"), edge("l3", "l4")},
            },
        },
        "tree_with_missing_leaf": {
            "expected_candidate_geometry_id": "tree",
            "hidden_edges": tree,
            "observed_edges": tree - {edge("t2", "t5")},
            "heldout_edges": {edge("t2", "t5")},
            "destructive_observed_edges": {edge("t0", "t1"), edge("t1", "t3")},
            "candidates": {
                "tree": tree,
                "line": {edge("t3", "t1"), edge("t1", "t0"), edge("t0", "t2"), edge("t2", "t5")},
                "star": {edge("t0", "t1"), edge("t0", "t2"), edge("t0", "t3"), edge("t0", "t4"), edge("t0", "t5")},
                "tree_plus_cycle": tree | {edge("t3", "t4")},
                "grid_fragment": {edge("t0", "t1"), edge("t1", "t2"), edge("t2", "t3"), edge("t3", "t4"), edge("t4", "t5")},
            },
        },
        "cycle_with_two_branches": {
            "expected_candidate_geometry_id": "cycle_with_two_branches",
            "hidden_edges": cycle_two_branch,
            "observed_edges": cycle_two_branch - {edge("b3", "b4")},
            "heldout_edges": {edge("b3", "b4")},
            "destructive_observed_edges": {edge("b0", "b1"), edge("b1", "b2"), edge("b2", "x0")},
            "candidates": {
                "pure_cycle": cycle_edges("b", 8),
                "tree": (cycle_edges("b", 8) - {edge("b7", "b0")}) | {edge("b2", "x0"), edge("b5", "x1")},
                "cycle_with_one_branch": cycle_edges("b", 8) | {edge("b2", "x0")},
                "cycle_with_two_branches": cycle_two_branch,
                "grid_fragment": {edge("b0", "b1"), edge("b1", "b2"), edge("b2", "b3"), edge("b0", "b4"), edge("b4", "b5"), edge("b5", "b6"), edge("b6", "b7"), edge("b3", "b7")},
            },
        },
    }


def rank_fixture_candidates(spec: dict[str, Any], *, observed_edges: set[tuple[str, str]]) -> list[dict[str, Any]]:
    heldout_edges = spec["heldout_edges"]
    rankings: list[dict[str, Any]] = []
    for candidate_id, candidate_edges in sorted(spec["candidates"].items()):
        observed_hits = observed_edges & candidate_edges
        heldout_hits = heldout_edges & candidate_edges
        observed_recall = len(observed_hits) / len(observed_edges) if observed_edges else 0.0
        observed_precision = len(observed_hits) / len(candidate_edges) if candidate_edges else 0.0
        heldout_recall = len(heldout_hits) / len(heldout_edges) if heldout_edges else 0.0
        score = (0.7 * observed_recall) + (0.3 * observed_precision)
        rankings.append(
            {
                "candidate_geometry_id": candidate_id,
                "assembly_method": "observed_edge_precision_recall_baseline_v0",
                "observed_edge_recall": round(observed_recall, 6),
                "observed_edge_precision": round(observed_precision, 6),
                "heldout_edge_recall": round(heldout_recall, 6),
                "score": round(score, 6),
                "fingerprint": graph_fingerprint(candidate_edges),
                "candidate_edges_rendered": False,
            }
        )
    return sorted(rankings, key=lambda item: (-float(item["score"]), str(item["candidate_geometry_id"])))


def common_observer_frame(fixture_id: str, *, component: str, projection_operator: str, measurement_operator: str) -> dict[str, Any]:
    return {
        "model_id": "synthetic_reconstruction_ladder_v0",
        "run_id": f"oster_synthetic_reconstruction_ladder_{fixture_id}_run_v0",
        "prompt_family": "synthetic_partial_geometry_probe",
        "layer_or_state_index": 0,
        "token_or_time_index": 0,
        "component": component,
        "projection_operator": projection_operator,
        "metric_family": "graph_edge_precision_recall",
        "measurement_operator": measurement_operator,
    }


def common_provenance(fixture_id: str, source_record_ids: list[str] | None = None) -> dict[str, Any]:
    return {
        "source_record_ids": source_record_ids or [],
        "source_manifest_ids": [f"oster_synthetic_reconstruction_ladder_{fixture_id}_manifest_v0"],
        "producer": "neural_geometry.oster_synthetic_reconstruction_ladder",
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


def common_record_fields(*, fixture_id: str, object_type: str, record_id: str, structure_status: str, observer_frame: dict[str, Any], provenance: dict[str, Any], uncertainty: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "sno.oster_record.v0",
        "object_type": object_type,
        "record_id": record_id,
        "created_at": utc_timestamp(),
        "evidence_class": "OSTER_SYNTHETIC_RECONSTRUCTION_LADDER_RECORD",
        "claim_classification": "oster_synthetic_reconstruction_ladder_record_not_research_evidence",
        "observer_frame": observer_frame,
        "provenance": provenance,
        "uncertainty": uncertainty,
        "raw_payload_policy": raw_payload_policy(),
        "structure_status": structure_status,
        "limitations": [
            "not research evidence",
            "not true latent geometry",
            f"synthetic fixture {fixture_id} only; no model, behavior, steering, or production validity",
        ],
    }


def build_fixture_records(fixture_id: str, spec: dict[str, Any], rankings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    observed_edges = spec["observed_edges"]
    coverage = len(observed_edges) / len(spec["hidden_edges"])
    observation = {
        **common_record_fields(
            fixture_id=fixture_id,
            object_type="TomographyObservation",
            record_id=f"observation_{fixture_id}_observed_edges_v0",
            structure_status="observed",
            observer_frame=common_observer_frame(
                fixture_id,
                component="synthetic_graph_edges",
                projection_operator="fixture_specific_edge_mask_v0",
                measurement_operator="partial_edge_observation",
            ),
            provenance=common_provenance(fixture_id),
            uncertainty=common_uncertainty(coverage_fraction=coverage, confidence_score=0.9, missingness_policy="fixture_specific_heldout_edges_for_validation"),
        ),
        "observation_id": f"observation_{fixture_id}_observed_edges_v0",
        "run_id": f"oster_synthetic_reconstruction_ladder_{fixture_id}_run_v0",
        "model_id": "synthetic_reconstruction_ladder_v0",
        "prompt_id": f"synthetic_probe_{fixture_id}_v0",
        "component": "synthetic_graph_edges",
        "projection_operator": "fixture_specific_edge_mask_v0",
        "measurement_ref": {
            "measurement_kind": "edge_list_summary",
            "observed_edge_count": len(observed_edges),
            "heldout_edge_count": len(spec["heldout_edges"]),
            "edge_values_rendered": False,
        },
    }
    partial = {
        **common_record_fields(
            fixture_id=fixture_id,
            object_type="PartialGeography",
            record_id=f"partial_geography_{fixture_id}_patch_v0",
            structure_status="derived",
            observer_frame=common_observer_frame(
                fixture_id,
                component="synthetic_graph_patch",
                projection_operator="fixture_specific_edge_mask_v0",
                measurement_operator="graph_patch_derivation",
            ),
            provenance=common_provenance(fixture_id, [str(observation["record_id"])]),
            uncertainty=common_uncertainty(coverage_fraction=coverage, confidence_score=0.86, missingness_policy="derived_from_masked_edge_observation"),
        ),
        "geography_id": f"partial_geography_{fixture_id}_patch_v0",
        "observation_ids": [observation["observation_id"]],
        "local_chart_type": "graph_patch",
        "invariants": {
            "metric": graph_fingerprint(observed_edges),
            "topological": {"closure_or_branch_status": "partially_observed"},
            "uncertainty": {"heldout_edge_count": len(spec["heldout_edges"]), "edge_values_rendered": False},
        },
        "confidence": 0.86,
    }
    candidates = [
        {
            **common_record_fields(
                fixture_id=fixture_id,
                object_type="CandidateGeometry",
                record_id=f"candidate_geometry_{fixture_id}_{candidate['candidate_geometry_id']}_v0",
                structure_status="inferred",
                observer_frame=common_observer_frame(
                    fixture_id,
                    component="candidate_graph_atlas",
                    projection_operator="observed_edge_precision_recall_baseline_v0",
                    measurement_operator="candidate_geometry_scoring",
                ),
                provenance=common_provenance(fixture_id, [str(partial["record_id"])]),
                uncertainty=common_uncertainty(coverage_fraction=coverage, confidence_score=float(candidate["score"]), missingness_policy="candidate_scored_against_observed_edges_only"),
            ),
            "candidate_geometry_id": candidate["candidate_geometry_id"],
            "source_geographies": [partial["geography_id"]],
            "geometry_type": "graph_atlas",
            "assembly_method": candidate["assembly_method"],
            "posterior_score": candidate["score"],
            "validation_metrics": {
                "observed_edge_recall": candidate["observed_edge_recall"],
                "observed_edge_precision": candidate["observed_edge_precision"],
                "heldout_edge_recall": candidate["heldout_edge_recall"],
                "candidate_edges_rendered": False,
            },
        }
        for candidate in rankings
    ]
    top = rankings[0]
    reconstruction = {
        **common_record_fields(
            fixture_id=fixture_id,
            object_type="ReconstructionAttempt",
            record_id=f"reconstruction_attempt_{fixture_id}_baseline_v0",
            structure_status="inferred",
            observer_frame=common_observer_frame(
                fixture_id,
                component="graph_assembly_baseline",
                projection_operator="observed_edge_precision_recall_baseline_v0",
                measurement_operator="candidate_ranking",
            ),
            provenance=common_provenance(fixture_id, [str(partial["record_id"])]),
            uncertainty=common_uncertainty(coverage_fraction=coverage, confidence_score=float(top["score"]), missingness_policy="heldout_edges_used_for_validation_not_ranking"),
        ),
        "reconstruction_attempt_id": f"reconstruction_attempt_{fixture_id}_baseline_v0",
        "source_geographies": [partial["geography_id"]],
        "candidate_geometry_ids": [item["candidate_geometry_id"] for item in rankings],
        "method": "observed_edge_precision_recall_baseline_v0",
        "status": "expected_candidate_ranked_top" if top["candidate_geometry_id"] == spec["expected_candidate_geometry_id"] else "expected_candidate_not_ranked_top",
        "failure_modes": [] if top["candidate_geometry_id"] == spec["expected_candidate_geometry_id"] else ["incorrect_top_candidate"],
    }
    return [observation, partial, *candidates, reconstruction]


def fixture_report(fixture_id: str, spec: dict[str, Any]) -> dict[str, Any]:
    rankings = rank_fixture_candidates(spec, observed_edges=spec["observed_edges"])
    control_rankings = rank_fixture_candidates(spec, observed_edges=spec["destructive_observed_edges"])
    expected = spec["expected_candidate_geometry_id"]
    return {
        "fixture_id": fixture_id,
        "expected_candidate_geometry_id": expected,
        "hidden_geometry_summary": {
            "node_count": len({node for pair in spec["hidden_edges"] for node in pair}),
            "hidden_edge_count": len(spec["hidden_edges"]),
            "observed_edge_count": len(spec["observed_edges"]),
            "heldout_edge_count": len(spec["heldout_edges"]),
            "edge_values_rendered": False,
            "fingerprint": graph_fingerprint(spec["hidden_edges"]),
        },
        "candidate_set": sorted(spec["candidates"]),
        "records": build_fixture_records(fixture_id, spec, rankings),
        "primary_reconstruction": {
            "ranking_method": "observed_edge_precision_recall_baseline_v0",
            "rankings": rankings,
            "top_candidate_geometry_id": rankings[0]["candidate_geometry_id"],
            "score_margin": score_margin(rankings),
            "heldout_validation_used_for_ranking": False,
            "passed": rankings[0]["candidate_geometry_id"] == expected and float(rankings[0]["heldout_edge_recall"]) == 1.0,
        },
        "destructive_masked_control": {
            "control_id": f"{fixture_id}_minimal_patch_ambiguous_control_v0",
            "ranking_method": "observed_edge_precision_recall_baseline_v0",
            "observed_edge_count": len(spec["destructive_observed_edges"]),
            "rankings": control_rankings,
            "top_candidate_geometry_id": control_rankings[0]["candidate_geometry_id"],
            "score_margin": score_margin(control_rankings),
            "control_exposes_ambiguity": control_rankings[0]["candidate_geometry_id"] != expected or float(score_margin(control_rankings) or 0.0) < 0.05,
        },
    }


def build_oster_synthetic_reconstruction_ladder() -> dict[str, Any]:
    object_model_contract = build_oster_object_model_contract()
    fixtures = [fixture_report(fixture_id, spec) for fixture_id, spec in fixture_specs().items()]
    return {
        "schema_version": OSTER_RECONSTRUCTION_LADDER_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": OSTER_RECONSTRUCTION_LADDER_EVIDENCE_CLASS,
        "claim_classification": OSTER_RECONSTRUCTION_LADDER_CLAIM_CLASSIFICATION,
        "ladder_id": "oster_synthetic_reconstruction_ladder_v0",
        "object_model_contract": object_model_contract,
        "object_model_contract_validation": validate_oster_object_model_contract(object_model_contract),
        "fixture_count": len(fixtures),
        "fixtures": fixtures,
        "summary": {
            "required_fixtures": REQUIRED_FIXTURES,
            "passed_fixture_count": sum(1 for item in fixtures if item["primary_reconstruction"]["passed"]),
            "all_primary_reconstructions_passed": all(bool(item["primary_reconstruction"]["passed"]) for item in fixtures),
            "all_controls_expose_ambiguity": all(bool(item["destructive_masked_control"]["control_exposes_ambiguity"]) for item in fixtures),
            "raw_payload_content_rendered": False,
        },
        "limitations": [
            "synthetic reconstruction ladder only; not research evidence",
            "candidate rankings use deterministic graph overlap on toy fixtures, not model activations or behavior",
            "successful synthetic reconstruction does not validate SNO, topology recovery, DSSM truth, steering, production readiness, or quantum utility",
            "candidate geometries remain inferred structures and are not true latent geometry ground truth for real models",
        ],
    }


def validate_fixture(item: dict[str, Any], *, contract: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    fixture_id = str(item.get("fixture_id"))
    spec = fixture_specs().get(fixture_id)
    if spec is None:
        errors.append("unknown_fixture_id")
        expected = None
    else:
        expected = spec["expected_candidate_geometry_id"]
    if item.get("expected_candidate_geometry_id") != expected:
        errors.append("invalid_expected_candidate")
    if sorted(item.get("candidate_set", [])) != sorted(spec["candidates"] if spec else []):
        errors.append("invalid_candidate_set")
    primary = dict_value(item.get("primary_reconstruction"))
    rankings = list_value(primary.get("rankings"))
    if not rankings:
        errors.append("missing_primary_rankings")
    else:
        top = rankings[0] if isinstance(rankings[0], dict) else {}
        if top.get("candidate_geometry_id") != expected:
            errors.append("expected_candidate_not_top")
        if float(top.get("heldout_edge_recall") or 0.0) < 1.0:
            errors.append("expected_candidate_failed_heldout_validation")
    if primary.get("heldout_validation_used_for_ranking") is not False:
        errors.append("heldout_validation_must_not_be_used_for_ranking")
    if primary.get("passed") is not True:
        errors.append("primary_reconstruction_not_passed")
    control = dict_value(item.get("destructive_masked_control"))
    if control.get("control_exposes_ambiguity") is not True:
        errors.append("destructive_control_did_not_expose_ambiguity")
    record_errors: list[dict[str, Any]] = []
    for record in list_value(item.get("records")):
        if isinstance(record, dict):
            validation = validate_oster_record(record, contract=contract)
            if not validation["valid"]:
                record_errors.append(validation)
        else:
            record_errors.append({"valid": False, "errors": ["invalid_record_entry"]})
    if record_errors:
        errors.append("invalid_oster_records")
    return {
        "fixture_id": fixture_id,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "top_candidate_geometry_id": primary.get("top_candidate_geometry_id"),
        "control_exposes_ambiguity": control.get("control_exposes_ambiguity"),
        "record_error_count": len(record_errors),
        "record_errors": record_errors,
    }


def validate_oster_synthetic_reconstruction_ladder(report: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if report.get("schema_version") != OSTER_RECONSTRUCTION_LADDER_SCHEMA_VERSION:
        errors.append("invalid_schema_version")
    if report.get("evidence_class") != OSTER_RECONSTRUCTION_LADDER_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if report.get("claim_classification") != OSTER_RECONSTRUCTION_LADDER_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    contract = dict_value(report.get("object_model_contract"))
    if dict_value(report.get("object_model_contract_validation")).get("valid") is not True:
        errors.append("invalid_object_model_contract")
    fixtures = [item for item in list_value(report.get("fixtures")) if isinstance(item, dict)]
    fixture_ids = sorted(str(item.get("fixture_id")) for item in fixtures)
    if fixture_ids != sorted(REQUIRED_FIXTURES):
        errors.append("missing_required_fixtures")
    fixture_validations = [validate_fixture(item, contract=contract) for item in fixtures]
    if any(not item["valid"] for item in fixture_validations):
        errors.append("invalid_fixture_report")
    summary = dict_value(report.get("summary"))
    if summary.get("all_primary_reconstructions_passed") is not True:
        errors.append("not_all_primary_reconstructions_passed")
    if summary.get("all_controls_expose_ambiguity") is not True:
        errors.append("not_all_controls_expose_ambiguity")
    if summary.get("raw_payload_content_rendered") is not False:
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
        "schema_version": OSTER_RECONSTRUCTION_LADDER_VALIDATION_SCHEMA_VERSION,
        "evidence_class": OSTER_RECONSTRUCTION_LADDER_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": OSTER_RECONSTRUCTION_LADDER_VALIDATION_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "fixture_count": len(fixtures),
        "passed_fixture_count": summary.get("passed_fixture_count"),
        "all_primary_reconstructions_passed": summary.get("all_primary_reconstructions_passed"),
        "all_controls_expose_ambiguity": summary.get("all_controls_expose_ambiguity"),
        "fixture_validations": fixture_validations,
        "prohibited_key_paths": prohibited_keys,
        "prohibited_substrings_present": prohibited_substrings,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a synthetic OSTER reconstruction ladder report.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, Path(args.repo_root).resolve())
    report = build_oster_synthetic_reconstruction_ladder()
    write_json(output, report)
    validation = validate_oster_synthetic_reconstruction_ladder(report)
    print(json.dumps({"report": str(output), "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a synthetic OSTER reconstruction ladder report.")
    parser.add_argument("--report", required=True, type=Path)
    args = parser.parse_args(argv)
    validation = validate_oster_synthetic_reconstruction_ladder(load_json(Path(args.report).resolve()))
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
