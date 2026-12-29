from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any, Iterable

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.cli_validation import emit_validation_result


SCHEMA_VERSION = "sno.neural_geometry_capacity_jump_preregistration.v1"
VALIDATION_SCHEMA_VERSION = (
    "sno.neural_geometry_capacity_jump_preregistration_validation.v1"
)
PREREGISTRATION_ID = "neural_geometry_capacity_jump_410m_12b_v1"
EVIDENCE_CLASS = "PREEXECUTION_EXPLORATORY_CAPACITY_HYPOTHESIS_PREREGISTRATION"
CLAIM_CLASSIFICATION = (
    "capacity_hypothesis_contract_not_model_execution_pocket_or_scientific_evidence"
)
SPEC_PATH = Path(
    "protocols/measurement_contracts/neural_geometry_capacity_jump_preregistration_v1.json"
)
MODEL_REGISTRY_PATH = Path("protocols/models/small_causal_lms_v0.json")
FAILURE_REVIEW_PATH = Path(
    "docs/reviews/stage2g-v3-development-failure-review-2026-08-04.md"
)
MODEL_REGISTRY_CANONICAL_SHA256 = (
    "d9bd80ebc2b38b23bdcab6f6e69eeb4b1f9b58a9ecfd7094b37729cb12d00595"
)
FAILURE_REVIEW_DOCUMENT_SHA256 = (
    "5ccaadee6a2f7834fa78d3d7cfa5b2c9bb2d40d10695135599957639d84ab31c"
)
SPEC_CANONICAL_SHA256 = (
    "f43ba033668c16c504469ba91993b83333b28349321b50819a7d296bad672931"
)

MODEL_KEYS = ("pythia410m", "pythia12b")
PROMPT_CONTROL_PAIRS = (
    ("letters_multitemplate_v0", "letters_multitemplate_shuffled_labels_v0"),
    ("clock_hours_v0", "clock_hours_shuffled_labels_v0"),
    ("compass_octants_v0", "compass_octants_shuffled_labels_v0"),
    ("chromatic_notes_v0", "chromatic_notes_shuffled_labels_v0"),
    ("mod10_residues_v0", "mod10_residues_shuffled_labels_v0"),
)
CONTINUOUS_ENDPOINTS = (
    "distance_rank_margin_positive_minus_shuffled_control",
    "projection_shadow_error_margin_shuffled_control_minus_positive",
    "cross_template_persistence_margin_positive_minus_shuffled_control",
)
PROHIBITED_RESULT_OR_PAYLOAD_FIELDS = {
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
    "selected_threshold",
}


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _iter_field_names(value: object) -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _iter_field_names(child)
    elif isinstance(value, list | tuple):
        for child in value:
            yield from _iter_field_names(child)


def _model_contract(registry: dict[str, Any], model_key: str) -> dict[str, Any]:
    models = registry.get("models")
    if not isinstance(models, list):
        raise ValueError("capacity jump requires a model registry models list")
    matches = [entry for entry in models if entry.get("model_key") == model_key]
    if len(matches) != 1:
        raise ValueError(f"capacity jump requires exactly one {model_key} registry entry")
    entry = matches[0]
    expected = {
        "pythia410m": {
            "model_id": "EleutherAI/pythia-410m-deduped",
            "revision": "c4fc8d586d62df497f1f9b69d66d3ca419992d3e",
            "hidden_state_tensor_count": 25,
            "layer_indices": [12, 24],
        },
        "pythia12b": {
            "model_id": "EleutherAI/pythia-12b-deduped",
            "revision": "39c1bd94f9dbe4ebd1d191f364cb33a2e5c47707",
            "hidden_state_tensor_count": 37,
            "layer_indices": [18, 36],
        },
    }[model_key]
    observed = {
        "model_id": entry.get("model_id"),
        "revision": entry.get("revision"),
        "hidden_state_tensor_count": entry.get("hidden_state_tensor_count"),
        "layer_indices": entry.get("default_layer_indices"),
    }
    if observed != expected or entry.get("family") != "gpt_neox":
        raise ValueError(f"capacity jump {model_key} registry binding mismatch")
    return {
        "model_key": model_key,
        **expected,
        "family": "gpt_neox",
        "checkpoint_maturity": "final_deduplicated_pythia_checkpoint",
        "depth_fractions": [0.5, 1.0],
    }


def build_capacity_jump_preregistration(
    *,
    model_registry: dict[str, Any],
    failure_review_sha256: str,
) -> dict[str, Any]:
    if canonical_json_sha256(model_registry) != MODEL_REGISTRY_CANONICAL_SHA256:
        raise ValueError("capacity jump requires the frozen local model registry")
    if failure_review_sha256 != FAILURE_REVIEW_DOCUMENT_SHA256:
        raise ValueError("capacity jump requires the exact Stage 2G v3 failure review")
    return {
        "schema_version": SCHEMA_VERSION,
        "preregistration_id": PREREGISTRATION_ID,
        "evidence_class": EVIDENCE_CLASS,
        "claim_classification": CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "research_question": (
            "does a discontinuous increase from Pythia 410M to Pythia 12B reveal "
            "stronger or denser reproducible geometric pocket candidates under a fixed "
            "opportunity-normalized search"
        ),
        "hypotheses": {
            "capacity_conditioned_primary": (
                "Pythia 12B has larger continuous positive-versus-control geometry margins "
                "or higher opportunity-normalized pocket-candidate density than Pythia 410M"
            ),
            "opportunity_surface_alternative": (
                "absolute candidate count increases while candidate density and strength remain "
                "stable, indicating more search surface rather than a substrate threshold"
            ),
            "resolution_alternative": (
                "continuous margins improve without a preregistered pocket classification, "
                "indicating observer resolution or superposition limits"
            ),
            "metric_artifact_alternative": (
                "continuous endpoints vary smoothly while only a later binary label jumps"
            ),
            "null_or_theory_risk": (
                "12B does not improve continuous margins or density, increasing suspicion on "
                "the elicitation, observer, measurement, or pocket theory"
            ),
        },
        "lineage_boundary": {
            "stage2g_v3_failure_review": {
                "path": str(FAILURE_REVIEW_PATH),
                "document_sha256": FAILURE_REVIEW_DOCUMENT_SHA256,
                "disposition_preserved": "NO_RETRY",
            },
            "relationship_to_stage2g": (
                "separate exploratory capacity hypothesis; not a Stage 2G retry, successor, "
                "support replacement, or claim-bearing continuation"
            ),
            "stage2g_support_read_or_reused": False,
        },
        "model_registry_binding": {
            "path": str(MODEL_REGISTRY_PATH),
            "canonical_sha256": MODEL_REGISTRY_CANONICAL_SHA256,
            "models": [
                _model_contract(model_registry, model_key) for model_key in MODEL_KEYS
            ],
            "same_family_required": True,
            "same_training_data_order_family_property_required": True,
            "intermediate_models_1b_through_6_9b_in_primary_contrast": False,
        },
        "observer_frame_contract": {
            "token_position": "final_token",
            "representation": "residual_stream_hidden_state",
            "depth_normalization": "matched_fraction_of_hidden_state_depth",
            "depth_fractions": [0.5, 1.0],
            "model_layer_mapping_frozen_in_registry_binding": True,
            "adaptive_layer_search": "forbidden",
        },
        "prompt_and_control_contract": {
            "pair_count": len(PROMPT_CONTROL_PAIRS),
            "pairs": [
                {"positive_prompt_set_id": positive, "control_prompt_set_id": control}
                for positive, control in PROMPT_CONTROL_PAIRS
            ],
            "same_prompt_ids_templates_and_order_across_models": True,
            "positive_and_control_processed_as_matched_pair": True,
            "prompt_text_embedded_in_preregistration": False,
            "adaptive_prompt_search": "forbidden",
        },
        "search_budget_contract": {
            "model_count": 2,
            "depth_fraction_count_per_model": 2,
            "prompt_control_pair_count": len(PROMPT_CONTROL_PAIRS),
            "condition_count_per_pair": 2,
            "standardized_model_layer_family_condition_cells": 40,
            "identical_cells_per_model": 20,
            "fixed_before_execution": True,
            "opportunity_normalization_unit": "model_layer_prompt_family_cell",
            "unplanned_scan_or_best_layer_selection": "forbidden",
        },
        "endpoint_contract": {
            "continuous_endpoint_ids": list(CONTINUOUS_ENDPOINTS),
            "primary_reporting": [
                "absolute_pocket_candidate_count",
                "pocket_candidate_density_per_standardized_search_cell",
                "continuous_endpoint_strength_by_model_and_depth_fraction",
                "cross_prompt_family_replication_count",
            ],
            "binary_only_conclusion": "forbidden",
            "pocket_candidate_definition": (
                "all continuous endpoint and persistence gates pass in one frozen "
                "model-layer-prompt-family cell under the preexecution analysis spec"
            ),
            "numeric_thresholds_selected_here": False,
            "analysis_spec_required_before_any_model_execution": True,
            "causal_intervention_endpoint": "deferred_and_not_authorized",
        },
        "multiplicity_and_uncertainty": {
            "family": "all_frozen_model_layer_prompt_family_cells",
            "method": "paired_sign_flip_max_statistic_familywise_error_control",
            "familywise_alpha": 0.05,
            "resample_count": 10000,
            "random_seed": 62041,
            "matched_unit": "positive_shuffled_control_prompt_template_pair",
            "effect_sizes_and_intervals_reported_even_when_gate_fails": True,
            "exact_cell_statistic_frozen_in_required_analysis_spec": True,
            "post_execution_multiplicity_change": "forbidden",
        },
        "resource_stop_contract": {
            "one_model_resident_at_a_time": True,
            "410m_and_12b_concurrent_residency": "forbidden",
            "preload_available_memory_minimum": (
                "1.35_times_declared_model_weight_bytes_plus_8_GiB"
            ),
            "runtime_available_memory_floor_gib": 8,
            "swap_delta_from_preload_baseline_bytes_maximum": 0,
            "positive_swap_delta_action": "abort_and_preserve_failure_receipt",
            "runtime_memory_floor_breach_action": "abort_and_preserve_failure_receipt",
            "model_release_required_between_models": True,
            "post_release_available_memory_minimum_fraction_of_preload": 0.9,
            "remaining_model_process_after_release": "fail_closed",
            "automatic_retry_after_resource_stop": "forbidden",
        },
        "artifact_policy": {
            "generated_location": "outside_git",
            "aggregate_and_digest_only_in_claim_review": True,
            "raw_prompts_in_report": False,
            "raw_activations_in_report": False,
            "raw_logits_in_report": False,
            "per_case_payloads_in_report": False,
            "failure_receipt_required": True,
            "wandb_mode": "offline",
        },
        "interpretation_contract": {
            "absolute_count_up_density_and_strength_flat": "opportunity_surface_supported",
            "density_or_strength_up_with_replication": "capacity_conditioned_substrate_supported",
            "continuous_change_without_frozen_binary_gate": "resolution_limit_supported",
            "binary_jump_with_smooth_continuous_endpoints": "metric_artifact_supported",
            "no_12b_improvement": "elicitation_observer_measurement_or_theory_at_risk",
            "single_family_or_single_layer_only": "nonreplicating_local_candidate_only",
            "causal_or_mechanistic_claim": "not_permitted",
        },
        "execution_boundary": {
            "contract_only": True,
            "model_cache_read": False,
            "model_load_authorized": False,
            "model_inference_authorized": False,
            "payload_generation_authorized": False,
            "metric_execution_authorized": False,
            "stage2g_role_reopened": False,
            "next_authorized_artifact": (
                "payload_free_capacity_jump_analysis_and_runner_contract"
            ),
        },
        "limitations": [
            "a controlled two-endpoint scale contrast cannot localize a smooth scaling transition",
            "matched Pythia family membership reduces but does not eliminate size-dependent confounding",
            "passing this validator does not authorize model loading or establish a pocket",
            "any later execution remains exploratory and separate from claim-bearing Stage 2G evidence",
        ],
    }


def validate_capacity_jump_preregistration(
    payload: dict[str, Any],
    *,
    model_registry: dict[str, Any],
    failure_review_sha256: str,
) -> dict[str, Any]:
    expected = build_capacity_jump_preregistration(
        model_registry=model_registry,
        failure_review_sha256=failure_review_sha256,
    )
    errors: list[str] = []
    if payload.get("schema_version") != SCHEMA_VERSION:
        errors.append("capacity_jump_schema_version_mismatch")
    prohibited = PROHIBITED_RESULT_OR_PAYLOAD_FIELDS.intersection(
        _iter_field_names(payload)
    )
    if prohibited:
        errors.append("capacity_jump_contains_result_or_payload_fields")
    boundary = payload.get("execution_boundary")
    if not isinstance(boundary, dict) or any(
        boundary.get(key) is not False
        for key in (
            "model_cache_read",
            "model_load_authorized",
            "model_inference_authorized",
            "payload_generation_authorized",
            "metric_execution_authorized",
            "stage2g_role_reopened",
        )
    ):
        errors.append("capacity_jump_execution_authority_must_remain_false")
    if payload.get("search_budget_contract") != expected["search_budget_contract"]:
        errors.append("capacity_jump_search_budget_mismatch")
    if payload.get("resource_stop_contract") != expected["resource_stop_contract"]:
        errors.append("capacity_jump_resource_stop_contract_mismatch")
    if payload.get("multiplicity_and_uncertainty") != expected[
        "multiplicity_and_uncertainty"
    ]:
        errors.append("capacity_jump_multiplicity_contract_mismatch")
    if payload != expected:
        errors.append("capacity_jump_preregistration_does_not_match_frozen_builder")
    digest = canonical_json_sha256(payload)
    if digest != SPEC_CANONICAL_SHA256:
        errors.append("capacity_jump_preregistration_canonical_sha256_mismatch")
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": errors,
        "preregistration_id": payload.get("preregistration_id"),
        "canonical_sha256": digest,
        "model_registry_read": True,
        "failure_review_digest_checked": True,
        "stage2g_support_read": False,
        "model_cache_read": False,
        "model_inference_used": False,
        "payload_generated": False,
        "execution_authorized": False,
        "next_step": expected["execution_boundary"]["next_authorized_artifact"],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate the payload-free 410M-versus-12B capacity-jump preregistration."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--spec", type=Path, default=SPEC_PATH)
    parser.add_argument("--model-registry", type=Path, default=MODEL_REGISTRY_PATH)
    parser.add_argument("--failure-review", type=Path, default=FAILURE_REVIEW_PATH)
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    try:
        payload = load_json_object(root / args.spec)
        registry = load_json_object(root / args.model_registry)
        failure_review_sha256 = _sha256_file(root / args.failure_review)
        report = validate_capacity_jump_preregistration(
            payload,
            model_registry=registry,
            failure_review_sha256=failure_review_sha256,
        )
    except (OSError, ValueError) as exc:
        report = {
            "schema_version": VALIDATION_SCHEMA_VERSION,
            "valid": False,
            "errors": [str(exc)],
            "stage2g_support_read": False,
            "model_cache_read": False,
            "model_inference_used": False,
            "payload_generated": False,
            "execution_authorized": False,
        }
    emit_validation_result(report)


if __name__ == "__main__":
    main()
