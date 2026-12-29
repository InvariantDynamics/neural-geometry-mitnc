from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Iterable

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.capacity_jump_analysis_runner_contract import (
    CONTRACT_CANONICAL_SHA256 as ANALYSIS_CONTRACT_SHA256,
    CONTRACT_ID as ANALYSIS_CONTRACT_ID,
    CONTRACT_PATH as ANALYSIS_CONTRACT_PATH,
)
from neural_geometry.capacity_jump_preregistration import (
    PREREGISTRATION_ID,
    SPEC_CANONICAL_SHA256 as PREREGISTRATION_SHA256,
    SPEC_PATH as PREREGISTRATION_PATH,
)
from neural_geometry.cli_validation import emit_validation_result


SCHEMA_VERSION = "sno.neural_geometry_capacity_jump_cell_universe_amendment.v1"
VALIDATION_SCHEMA_VERSION = (
    "sno.neural_geometry_capacity_jump_cell_universe_amendment_validation.v1"
)
AMENDMENT_ID = "neural_geometry_capacity_jump_cell_universe_amendment_v1"
EVIDENCE_CLASS = "PREEXECUTION_CELL_UNIVERSE_CONTRACT_CORRECTION"
CLAIM_CLASSIFICATION = (
    "cell_universe_correction_not_model_execution_pocket_or_scientific_evidence"
)
AMENDMENT_PATH = Path(
    "protocols/measurement_contracts/"
    "neural_geometry_capacity_jump_cell_universe_amendment_v1.json"
)
AMENDMENT_CANONICAL_SHA256 = (
    "ce267a645fbcfb63da4c4f051240f61d6d8b5ea24678ee5b52a0408e94666c92"
)

MODEL_COUNT = 2
DEPTH_FRACTION_COUNT_PER_MODEL = 2
PROMPT_FAMILY_COUNT = 5
INFERENTIAL_CELLS_PER_MODEL = 10
INFERENTIAL_CELLS_TOTAL = 20
CONDITION_ASSIGNMENTS_PER_CELL = 2
CONDITION_ASSIGNMENTS_PER_MODEL = 20
CONDITION_ASSIGNMENTS_TOTAL = 40
MAX_STAT_FAMILY_SIZE = 20

PROHIBITED_FIELDS = {
    "activation",
    "activations",
    "actual_decision",
    "case_rows",
    "hidden_state",
    "hidden_states",
    "logit",
    "logits",
    "metric_values",
    "model_output",
    "per_case_result",
    "pocket_count_observed",
    "prompt_text",
    "raw_payload",
    "result",
    "results",
}


def _iter_field_names(value: object) -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _iter_field_names(child)
    elif isinstance(value, list | tuple):
        for child in value:
            yield from _iter_field_names(child)


def build_capacity_jump_cell_universe_amendment(
    *,
    preregistration: dict[str, Any],
    analysis_contract: dict[str, Any],
) -> dict[str, Any]:
    if canonical_json_sha256(preregistration) != PREREGISTRATION_SHA256:
        raise ValueError("cell-universe amendment requires the frozen preregistration")
    if canonical_json_sha256(analysis_contract) != ANALYSIS_CONTRACT_SHA256:
        raise ValueError("cell-universe amendment requires the frozen analysis contract")

    return {
        "schema_version": SCHEMA_VERSION,
        "amendment_id": AMENDMENT_ID,
        "evidence_class": EVIDENCE_CLASS,
        "claim_classification": CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "upstream_bindings": {
            "preregistration": {
                "path": str(PREREGISTRATION_PATH),
                "preregistration_id": PREREGISTRATION_ID,
                "canonical_sha256": PREREGISTRATION_SHA256,
            },
            "analysis_runner_contract": {
                "path": str(ANALYSIS_CONTRACT_PATH),
                "contract_id": ANALYSIS_CONTRACT_ID,
                "canonical_sha256": ANALYSIS_CONTRACT_SHA256,
            },
        },
        "amendment_scope": {
            "reason": (
                "the preregistration conflated paired positive/control condition "
                "assignments with inferential model-layer-prompt-family cells"
            ),
            "changes_only_inconsistent_cell_counts_and_opportunity_interpretation": True,
            "changes_models_revisions_prompts_controls_layers_or_endpoints": False,
            "changes_gate_thresholds_or_inference_method": False,
            "changes_resource_or_runner_contract": False,
            "experiment_payload_or_capacity_result_used": False,
            "post_execution_selection_used": False,
        },
        "cell_universe_contract": {
            "inferential_cell_id": "model_key_depth_fraction_prompt_family",
            "inferential_dimensions": {
                "model_count": MODEL_COUNT,
                "depth_fraction_count_per_model": DEPTH_FRACTION_COUNT_PER_MODEL,
                "prompt_family_count": PROMPT_FAMILY_COUNT,
            },
            "inferential_cells_per_model": INFERENTIAL_CELLS_PER_MODEL,
            "inferential_cells_total": INFERENTIAL_CELLS_TOTAL,
            "condition_assignments": ["positive", "shuffled_control"],
            "condition_assignments_per_inferential_cell": (
                CONDITION_ASSIGNMENTS_PER_CELL
            ),
            "condition_assignments_per_model": CONDITION_ASSIGNMENTS_PER_MODEL,
            "condition_assignments_total": CONDITION_ASSIGNMENTS_TOTAL,
            "positive_and_control_are_one_matched_inferential_cell": True,
            "condition_assignments_are_separate_inferential_cells": False,
        },
        "density_and_multiplicity_contract": {
            "candidate_density_denominator_per_model": INFERENTIAL_CELLS_PER_MODEL,
            "candidate_density_formula": "passing_inferential_cells_divided_by_10",
            "models_pooled_for_density": False,
            "max_stat_family": "all_20_model_layer_prompt_family_inferential_cells",
            "max_stat_family_size": MAX_STAT_FAMILY_SIZE,
            "condition_assignments_enter_as_matched_pairs_not_separate_hypotheses": True,
        },
        "opportunity_surface_contract": {
            "identifiability": "not_separately_identifiable",
            "reason": (
                "both models have the same fixed 10-cell inferential denominator and "
                "the observer uses whole residual vectors"
            ),
            "absolute_count_and_density_can_diverge_within_model": False,
            "absolute_count_is_density_times_fixed_denominator": True,
            "opportunity_surface_supported_conclusion_permitted": False,
        },
        "supersession": {
            "superseded_upstream_fields": [
                {
                    "path": (
                        "preregistration.search_budget_contract."
                        "identical_cells_per_model"
                    ),
                    "upstream_value": 20,
                    "replacement_value": INFERENTIAL_CELLS_PER_MODEL,
                    "replacement_interpretation": "inferential_cells_per_model",
                },
                {
                    "path": "preregistration.hypotheses.opportunity_surface_alternative",
                    "upstream_value": (
                        "absolute candidate count increases while candidate density and "
                        "strength remain stable, indicating more search surface rather "
                        "than a substrate threshold"
                    ),
                    "replacement_value": "not_separately_identifiable",
                },
                {
                    "path": (
                        "preregistration.interpretation_contract."
                        "absolute_count_up_density_and_strength_flat"
                    ),
                    "upstream_value": "opportunity_surface_supported",
                    "replacement_value": "not_separately_identifiable",
                },
            ],
            "retained_clarifications_not_supersessions": {
                "preregistration.search_budget_contract.condition_count_per_pair": 2,
                "preregistration.search_budget_contract.standardized_model_layer_family_condition_cells": 40,
                "analysis_contract.analysis_contract.cell_aggregation.cell_count": 20,
                "analysis_contract.analysis_contract.inference.family": (
                    "all_20_model_layer_prompt_family_cells"
                ),
                "analysis_contract.analysis_contract.model_level_reporting.candidate_density": (
                    "candidate_count_divided_by_10"
                ),
                "analysis_contract.analysis_contract.capacity_interpretation.opportunity_surface_identifiability": (
                    "not_separately_identifiable_from_candidate_count_because_both_models_"
                    "have_the_same_10_cell_denominator_and_the_observer_uses_whole_"
                    "residual_vectors"
                ),
            },
            "all_other_upstream_fields_remain_frozen": True,
        },
        "execution_boundary": {
            "contract_only": True,
            "model_cache_read": False,
            "hardware_memory_read": False,
            "model_load_authorized": False,
            "model_inference_authorized": False,
            "payload_generation_authorized": False,
            "metric_execution_authorized": False,
            "capacity_one_shot_authorized": False,
            "existing_runner_authority_modified": False,
            "stage2g_role_reopened": False,
            "next_authorized_artifact": (
                "payload_free_cell_universe_validation_and_governance_wiring"
            ),
        },
        "limitations": [
            "this amendment corrects bookkeeping and interpretation only",
            "it does not establish a pocket or a capacity-conditioned effect",
            "it cannot identify an opportunity-surface mechanism under the frozen observer",
            "it does not authorize model, cache, hardware, payload, metric, or one-shot access",
        ],
    }


def validate_capacity_jump_cell_universe_amendment(
    payload: dict[str, Any],
    *,
    preregistration: dict[str, Any],
    analysis_contract: dict[str, Any],
) -> dict[str, Any]:
    expected = build_capacity_jump_cell_universe_amendment(
        preregistration=preregistration,
        analysis_contract=analysis_contract,
    )
    errors: list[str] = []
    if PROHIBITED_FIELDS.intersection(_iter_field_names(payload)):
        errors.append("cell_universe_amendment_contains_result_or_payload_fields")
    if payload.get("cell_universe_contract") != expected["cell_universe_contract"]:
        errors.append("cell_universe_contract_mismatch")
    if payload.get("density_and_multiplicity_contract") != expected[
        "density_and_multiplicity_contract"
    ]:
        errors.append("cell_universe_density_or_multiplicity_mismatch")
    if payload.get("opportunity_surface_contract") != expected[
        "opportunity_surface_contract"
    ]:
        errors.append("cell_universe_opportunity_interpretation_mismatch")
    if payload.get("supersession") != expected["supersession"]:
        errors.append("cell_universe_supersession_scope_mismatch")
    if payload != expected:
        errors.append("cell_universe_amendment_does_not_match_frozen_builder")

    digest = canonical_json_sha256(payload)
    if digest != AMENDMENT_CANONICAL_SHA256:
        errors.append("cell_universe_amendment_canonical_sha256_mismatch")

    boundary = payload.get("execution_boundary", {})
    if not isinstance(boundary, dict) or any(
        boundary.get(key) is not False
        for key in (
            "model_cache_read",
            "hardware_memory_read",
            "model_load_authorized",
            "model_inference_authorized",
            "payload_generation_authorized",
            "metric_execution_authorized",
            "capacity_one_shot_authorized",
            "existing_runner_authority_modified",
            "stage2g_role_reopened",
        )
    ):
        errors.append("cell_universe_amendment_execution_boundary_mismatch")

    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "amendment_id": payload.get("amendment_id"),
        "canonical_sha256": digest,
        "inferential_cells_per_model": INFERENTIAL_CELLS_PER_MODEL,
        "inferential_cells_total": INFERENTIAL_CELLS_TOTAL,
        "condition_assignments_total": CONDITION_ASSIGNMENTS_TOTAL,
        "candidate_density_denominator_per_model": INFERENTIAL_CELLS_PER_MODEL,
        "max_stat_family_size": MAX_STAT_FAMILY_SIZE,
        "opportunity_surface_identifiable": False,
        "model_cache_read": False,
        "hardware_memory_read": False,
        "model_loaded": False,
        "model_inference_used": False,
        "payload_generated": False,
        "capacity_one_shot_authorized": False,
        "stage2g_role_reopened": False,
        "scientific_claim_ready": False,
        "next_step": expected["execution_boundary"]["next_authorized_artifact"],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate the payload-free capacity-jump cell-universe amendment."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--amendment", type=Path, default=AMENDMENT_PATH)
    parser.add_argument("--preregistration", type=Path, default=PREREGISTRATION_PATH)
    parser.add_argument(
        "--analysis-contract", type=Path, default=ANALYSIS_CONTRACT_PATH
    )
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    try:
        report = validate_capacity_jump_cell_universe_amendment(
            load_json_object(root / args.amendment),
            preregistration=load_json_object(root / args.preregistration),
            analysis_contract=load_json_object(root / args.analysis_contract),
        )
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        report = {
            "schema_version": VALIDATION_SCHEMA_VERSION,
            "valid": False,
            "errors": [
                f"cell_universe_amendment_validation_error:{type(exc).__name__}:{exc}"
            ],
            "model_cache_read": False,
            "hardware_memory_read": False,
            "model_loaded": False,
            "model_inference_used": False,
            "payload_generated": False,
            "capacity_one_shot_authorized": False,
            "stage2g_role_reopened": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(report)


if __name__ == "__main__":
    main()
