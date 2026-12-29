from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any, Iterable, Sequence

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.capacity_jump_preregistration import (
    FAILURE_REVIEW_PATH,
    MODEL_REGISTRY_CANONICAL_SHA256,
    MODEL_REGISTRY_PATH,
    PROMPT_CONTROL_PAIRS,
    SPEC_CANONICAL_SHA256 as PREREGISTRATION_CANONICAL_SHA256,
    SPEC_PATH as PREREGISTRATION_PATH,
)
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.structure_recovery import spearman_correlation


SCHEMA_VERSION = "sno.neural_geometry_capacity_jump_analysis_runner_contract.v1"
VALIDATION_SCHEMA_VERSION = (
    "sno.neural_geometry_capacity_jump_analysis_runner_contract_validation.v1"
)
CONTRACT_ID = "neural_geometry_capacity_jump_analysis_runner_contract_v1"
EVIDENCE_CLASS = "PAYLOAD_FREE_EXPLORATORY_CAPACITY_ANALYSIS_RUNNER_CONTRACT"
CLAIM_CLASSIFICATION = (
    "capacity_analysis_runner_contract_not_model_execution_pocket_or_scientific_evidence"
)
CONTRACT_PATH = Path(
    "protocols/measurement_contracts/neural_geometry_capacity_jump_analysis_runner_contract_v1.json"
)
CONTRACT_CANONICAL_SHA256 = (
    "cc2778a61d88bd582c44501d23c45c32d49a347f4ca8cf5913f5e4f531d12d28"
)
PROMPT_SET_ROOT = Path("protocols/prompt_sets")

RANK_MARGIN_THRESHOLD = 0.10
SHAPE_ERROR_MARGIN_THRESHOLD = 0.05
PERSISTENCE_MARGIN_THRESHOLD = 0.025
FAMILYWISE_ALPHA = 0.05
RESAMPLE_COUNT = 10000
RESAMPLE_SEED = 62041
MODEL_KEYS = ("pythia410m", "pythia12b")
LAYER_INDICES = {"pythia410m": (12, 24), "pythia12b": (18, 36)}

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
}


def _iter_field_names(value: object) -> Iterable[str]:
    if isinstance(value, dict):
        for key, child in value.items():
            yield str(key)
            yield from _iter_field_names(child)
    elif isinstance(value, list | tuple):
        for child in value:
            yield from _iter_field_names(child)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _finite_vector(values: Sequence[float], *, field: str) -> list[float]:
    output = [float(value) for value in values]
    if not output or any(not math.isfinite(value) for value in output):
        raise ValueError(f"{field} must contain finite support")
    return output


def fit_exploratory_shape_scale(
    expected_distances: Sequence[float], observed_distances: Sequence[float]
) -> float:
    expected = _finite_vector(expected_distances, field="expected_distances")
    observed = _finite_vector(observed_distances, field="observed_distances")
    if len(expected) != len(observed) or any(value < 0.0 for value in [*expected, *observed]):
        raise ValueError("shape scale requires equal nonnegative distance vectors")
    denominator = math.fsum(value * value for value in observed)
    if denominator <= 0.0:
        raise ValueError("shape scale requires positive observed-distance energy")
    return math.fsum(
        target * source for target, source in zip(expected, observed, strict=True)
    ) / denominator


def exploratory_shape_error(
    expected_distances: Sequence[float], observed_distances: Sequence[float]
) -> float:
    expected = _finite_vector(expected_distances, field="expected_distances")
    observed = _finite_vector(observed_distances, field="observed_distances")
    if len(expected) != len(observed):
        raise ValueError("shape error requires equal distance vectors")
    positive_expected = sorted(value for value in expected if value > 0.0)
    if not positive_expected:
        raise ValueError("shape error requires positive intrinsic distances")
    midpoint = len(positive_expected) // 2
    if len(positive_expected) % 2:
        median_positive = positive_expected[midpoint]
    else:
        median_positive = (
            positive_expected[midpoint - 1] + positive_expected[midpoint]
        ) / 2.0
    epsilon = max(1e-12 * median_positive, math.ulp(median_positive))
    scale = fit_exploratory_shape_scale(expected, observed)
    return math.fsum(
        abs(target - scale * source) / (target + epsilon)
        for target, source in zip(expected, observed, strict=True)
    ) / len(expected)


def template_contrast(
    *,
    positive_expected_distances: Sequence[float],
    control_expected_distances: Sequence[float],
    observed_distances: Sequence[float],
) -> dict[str, float]:
    positive_expected = _finite_vector(
        positive_expected_distances, field="positive_expected_distances"
    )
    control_expected = _finite_vector(
        control_expected_distances, field="control_expected_distances"
    )
    observed = _finite_vector(observed_distances, field="observed_distances")
    if len(positive_expected) != len(control_expected) or len(positive_expected) != len(
        observed
    ):
        raise ValueError("template contrast requires aligned distance vectors")
    positive_rank = spearman_correlation(observed, positive_expected)
    control_rank = spearman_correlation(observed, control_expected)
    positive_error = exploratory_shape_error(positive_expected, observed)
    control_error = exploratory_shape_error(control_expected, observed)
    return {
        "positive_rank": positive_rank,
        "control_rank": control_rank,
        "distance_rank_margin": positive_rank - control_rank,
        "positive_exploratory_shape_error": positive_error,
        "control_exploratory_shape_error": control_error,
        "projection_shape_error_margin": control_error - positive_error,
    }


def type7_quantile(values: Sequence[float], probability: float) -> float:
    support = sorted(_finite_vector(values, field="quantile_values"))
    if probability < 0.0 or probability > 1.0:
        raise ValueError("quantile probability must be in [0, 1]")
    position = (len(support) - 1) * probability
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    weight = position - lower
    return support[lower] * (1.0 - weight) + support[upper] * weight


def summarize_template_contrasts(contrasts: Sequence[dict[str, float]]) -> dict[str, float]:
    if len(contrasts) < 3:
        raise ValueError("cell summary requires at least three frozen templates")
    rank_margins = _finite_vector(
        [row["distance_rank_margin"] for row in contrasts], field="rank_margins"
    )
    error_margins = _finite_vector(
        [row["projection_shape_error_margin"] for row in contrasts],
        field="shape_error_margins",
    )
    persistence = min(
        type7_quantile(rank_margins, 0.25),
        type7_quantile(error_margins, 0.25),
    )
    return {
        "distance_rank_margin": math.fsum(rank_margins) / len(rank_margins),
        "projection_shape_error_margin": math.fsum(error_margins)
        / len(error_margins),
        "cross_template_persistence_margin": persistence,
        "joint_positive_template_fraction": sum(
            rank > 0.0 and error > 0.0
            for rank, error in zip(rank_margins, error_margins, strict=True)
        )
        / len(rank_margins),
    }


def jackknife_pseudovalues(full_statistic: float, leave_one_out: Sequence[float]) -> list[float]:
    support = _finite_vector(leave_one_out, field="leave_one_out")
    full = float(full_statistic)
    if not math.isfinite(full) or len(support) < 3:
        raise ValueError("jackknife requires one finite full statistic and at least three omissions")
    count = len(support)
    return [count * full - (count - 1) * value for value in support]


def _studentized_mean(values: Sequence[float]) -> float:
    support = _finite_vector(values, field="studentized_values")
    if len(support) < 3:
        raise ValueError("studentized mean requires at least three values")
    mean = math.fsum(support) / len(support)
    variance = math.fsum((value - mean) ** 2 for value in support) / (
        len(support) - 1
    )
    standard_error = math.sqrt(variance / len(support))
    if standard_error <= 1e-12:
        raise ValueError("studentized mean has degenerate standard error")
    return mean / standard_error


def max_stat_adjusted_pvalues(
    cell_pseudovalues: dict[str, dict[str, float]],
    *,
    resample_count: int = RESAMPLE_COUNT,
    seed: int = RESAMPLE_SEED,
) -> dict[str, float]:
    if not cell_pseudovalues or resample_count < 1:
        raise ValueError("max-stat requires cells and positive resample count")
    observed = {
        cell_id: _studentized_mean(list(unit_values.values()))
        for cell_id, unit_values in sorted(cell_pseudovalues.items())
    }
    unit_ids = sorted(
        {unit_id for unit_values in cell_pseudovalues.values() for unit_id in unit_values}
    )
    rng = random.Random(seed)
    exceedance_counts = {cell_id: 0 for cell_id in observed}
    for _ in range(resample_count):
        signs = {unit_id: (-1.0 if rng.getrandbits(1) else 1.0) for unit_id in unit_ids}
        null_max = max(
            _studentized_mean(
                [value * signs[unit_id] for unit_id, value in unit_values.items()]
            )
            for unit_values in cell_pseudovalues.values()
        )
        for cell_id, statistic in observed.items():
            if null_max >= statistic:
                exceedance_counts[cell_id] += 1
    return {
        cell_id: (exceedance_counts[cell_id] + 1) / (resample_count + 1)
        for cell_id in observed
    }


def leave_one_template_out_shape_error(
    template_expected: Sequence[Sequence[float]],
    template_observed: Sequence[Sequence[float]],
) -> float:
    """Cross-fit exploratory shape scale on T-1 templates and score on the held-out template (avoids in-sample scale fit)."""
    if len(template_expected) != len(template_observed) or len(template_expected) < 2:
        raise ValueError("leave_one_template_out_shape_error requires at least two aligned templates")
    fold_errors: list[float] = []
    for heldout in range(len(template_expected)):
        fit_expected: list[float] = []
        fit_observed: list[float] = []
        for idx in range(len(template_expected)):
            if idx == heldout:
                continue
            fit_expected.extend(float(v) for v in template_expected[idx])
            fit_observed.extend(float(v) for v in template_observed[idx])
        scale = fit_exploratory_shape_scale(fit_expected, fit_observed)
        eval_exp = _finite_vector(template_expected[heldout], field="heldout_expected")
        eval_obs = _finite_vector(template_observed[heldout], field="heldout_observed")
        positive_exp = sorted(v for v in eval_exp if v > 0.0)
        if not positive_exp:
            raise ValueError("heldout expected distances require positive support")
        mid = len(positive_exp) // 2
        median_pos = positive_exp[mid] if len(positive_exp) % 2 else (positive_exp[mid - 1] + positive_exp[mid]) / 2.0
        eps = max(1e-12 * median_pos, math.ulp(median_pos))
        fold_err = math.fsum(
            abs(t - scale * s) / (t + eps) for t, s in zip(eval_exp, eval_obs, strict=True)
        ) / len(eval_exp)
        fold_errors.append(fold_err)
    return math.fsum(fold_errors) / len(fold_errors)


def family_label_permutation_max_stat_pvalues(
    cell_templates: dict[str, dict[str, Any]],
    *,
    resample_count: int = RESAMPLE_COUNT,
    seed: int = RESAMPLE_SEED,
) -> dict[str, float]:
    """Westfall-Young max-stat permutation test permuting concept indices identically across all templates in a family.

    Avoids the dependent (template_id, label) jackknife sign-flip pseudoreplication by keeping repeated
    concept labels coupled across templates within each prompt family under H0.

    Each `cell_templates[cell_id]` entry must supply:
      - `family_id`: str
      - `structure`: dict (e.g. `{"type": "cycle", "cycle_size": 7}` or `{"type": "line"}`)
      - `label_count`: int (L)
      - `observed_distance_vectors`: list[list[float]] (one per template, aligned over the same L label order)
      - `positive_indices`: list[int] (length L)
    """
    if not cell_templates or resample_count < 1:
        raise ValueError("family_label_permutation_max_stat_pvalues requires cells and positive resample_count")

    def _graph_dists(indices: Sequence[int], structure: dict[str, Any]) -> list[float]:
        stype = structure.get("type")
        out: list[float] = []
        for i in range(len(indices)):
            for j in range(i + 1, len(indices)):
                d = abs(int(indices[i]) - int(indices[j]))
                if stype == "cycle":
                    csize = int(structure["cycle_size"])
                    d = min(d, csize - d)
                elif stype != "line":
                    raise ValueError(f"unsupported structure type: {stype!r}")
                out.append(float(d))
        return out

    def _cell_mean_spearman(spec: dict[str, Any], indices: Sequence[int]) -> float:
        expected = _graph_dists(indices, spec["structure"])
        corrs = [spearman_correlation(obs, expected) for obs in spec["observed_distance_vectors"]]
        return math.fsum(corrs) / len(corrs)

    observed = {
        cell_id: _cell_mean_spearman(spec, spec["positive_indices"])
        for cell_id, spec in sorted(cell_templates.items())
    }
    family_index_map: dict[str, list[int]] = {}
    for spec in cell_templates.values():
        fam = str(spec["family_id"])
        if fam not in family_index_map:
            family_index_map[fam] = list(spec["positive_indices"])

    rng = random.Random(seed)
    exceedances = {cell_id: 0 for cell_id in observed}
    for _ in range(resample_count):
        permuted_by_family: dict[str, list[int]] = {}
        for fam, base_indices in sorted(family_index_map.items()):
            shuffled = list(base_indices)
            rng.shuffle(shuffled)
            permuted_by_family[fam] = shuffled
        null_max = max(
            _cell_mean_spearman(spec, permuted_by_family[str(spec["family_id"])])
            for spec in cell_templates.values()
        )
        for cell_id, obs_stat in observed.items():
            if null_max >= obs_stat:
                exceedances[cell_id] += 1

    return {
        cell_id: (exceedances[cell_id] + 1) / (resample_count + 1)
        for cell_id in observed
    }


def _prompt_fixture_contract(
    repo_root: Path, positive_id: str, control_id: str
) -> dict[str, Any]:
    positive = load_json_object(repo_root / PROMPT_SET_ROOT / f"{positive_id}.json")
    control = load_json_object(repo_root / PROMPT_SET_ROOT / f"{control_id}.json")
    positive_prompts = positive.get("prompts")
    control_prompts = control.get("prompts")
    if not isinstance(positive_prompts, list) or not isinstance(control_prompts, list):
        raise ValueError("capacity prompt fixtures require prompt lists")
    fields = ("text", "template_id", "label")
    for field in fields:
        if [row.get(field) for row in positive_prompts] != [
            row.get(field) for row in control_prompts
        ]:
            raise ValueError(f"capacity prompt pair must match exactly on {field}")
    if control.get("control_of") != positive_id:
        raise ValueError("capacity control fixture must bind its positive fixture")
    positive_structure = positive.get("structure")
    control_structure = control.get("structure")
    if positive_structure != control_structure or not isinstance(positive_structure, dict):
        raise ValueError("capacity prompt pair structure contract mismatch")
    index_field = positive_structure.get("index_field")
    if not isinstance(index_field, str):
        raise ValueError("capacity prompt fixture requires an index field")
    positive_indices = [row.get(index_field) for row in positive_prompts]
    control_indices = [row.get(index_field) for row in control_prompts]
    if positive_indices == control_indices:
        raise ValueError("capacity control fixture must alter structural assignments")
    template_ids = sorted({str(row.get("template_id")) for row in positive_prompts})
    labels = sorted({str(row.get("label")) for row in positive_prompts})
    return {
        "positive_prompt_set_id": positive_id,
        "positive_canonical_sha256": canonical_json_sha256(positive),
        "control_prompt_set_id": control_id,
        "control_canonical_sha256": canonical_json_sha256(control),
        "prompt_count": len(positive_prompts),
        "template_ids": template_ids,
        "template_count": len(template_ids),
        "structure_label_count": len(labels),
        "structure_type": positive_structure.get("type"),
        "index_field": index_field,
        "prompt_text_template_and_label_identity_verified": True,
        "structural_assignment_differs": True,
        "forward_pass_source": positive_id,
        "control_forward_pass_deduplicated": True,
    }


def build_capacity_jump_analysis_runner_contract(
    *,
    repo_root: Path,
    preregistration: dict[str, Any],
    model_registry: dict[str, Any],
) -> dict[str, Any]:
    if canonical_json_sha256(preregistration) != PREREGISTRATION_CANONICAL_SHA256:
        raise ValueError("analysis runner requires the frozen capacity preregistration")
    if canonical_json_sha256(model_registry) != MODEL_REGISTRY_CANONICAL_SHA256:
        raise ValueError("analysis runner requires the frozen model registry")
    prompt_contracts = [
        _prompt_fixture_contract(repo_root, positive_id, control_id)
        for positive_id, control_id in PROMPT_CONTROL_PAIRS
    ]
    prompt_count_per_model = sum(item["prompt_count"] for item in prompt_contracts)
    return {
        "schema_version": SCHEMA_VERSION,
        "analysis_runner_contract_id": CONTRACT_ID,
        "evidence_class": EVIDENCE_CLASS,
        "claim_classification": CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "upstream_bindings": {
            "capacity_jump_preregistration": {
                "path": str(PREREGISTRATION_PATH),
                "id": preregistration["preregistration_id"],
                "canonical_sha256": PREREGISTRATION_CANONICAL_SHA256,
            },
            "model_registry": {
                "path": str(MODEL_REGISTRY_PATH),
                "canonical_sha256": MODEL_REGISTRY_CANONICAL_SHA256,
            },
            "stage2g_v3_failure_review": {
                "path": str(FAILURE_REVIEW_PATH),
                "bound_transitively_by_preregistration": True,
                "stage2g_support_read": False,
                "stage2g_role_reopened": False,
            },
        },
        "measured_object": {
            "state": "final_nonpadding_token_residual_stream_hidden_state",
            "layer_policy": {
                model_key: list(LAYER_INDICES[model_key]) for model_key in MODEL_KEYS
            },
            "template_frame": "one_vector_per_structure_label_within_template",
            "vector_preprocessing": [
                "subtract_template_structure_label_mean_vector",
                "L2_normalize_each_centered_vector",
                "fail_closed_on_zero_or_nonfinite_norm",
            ],
            "distance": "pairwise_cosine_distance_only",
            "euclidean_or_best_metric_selection": "forbidden",
            "control_semantics": (
                "same_model_activations_scored_against_frozen_shuffled_structural_assignments"
            ),
        },
        "prompt_fixture_bindings": {
            "pair_count": len(prompt_contracts),
            "pairs": prompt_contracts,
            "prompt_count_per_model": prompt_count_per_model,
            "condition_evaluations_per_model": prompt_count_per_model * 2,
            "duplicate_control_forward_passes": 0,
        },
        "analysis_contract": {
            "template_endpoints": {
                "distance_rank_margin_positive_minus_control": (
                    "Spearman(observed_cosine_distances,positive_graph_distances)-"
                    "Spearman(observed_cosine_distances,control_graph_distances)"
                ),
                "projection_shape_error_margin_control_minus_positive": (
                    "exploratory_scale_fitted_relative_shape_error(control)-"
                    "exploratory_scale_fitted_relative_shape_error(positive)"
                ),
                "shape_scale": "sum(d_graph*d_observed)/sum(d_observed_squared)",
                "shape_error_epsilon": (
                    "max(1e-12_times_median_positive_graph_distance,"
                    "ulp_of_median_positive_graph_distance)"
                ),
                "formal_metric_disposition": (
                    "exploratory_shape_endpoint_not_PSE_v1_PS_v1_or_formal_metric_evidence"
                ),
            },
            "cell_aggregation": {
                "cell_id": "model_key_depth_fraction_prompt_family",
                "cell_count": 20,
                "distance_rank_margin": "arithmetic_mean_over_frozen_templates",
                "projection_shape_error_margin": "arithmetic_mean_over_frozen_templates",
                "cross_template_persistence_margin": (
                    "minimum_of_type7_q25_rank_margins_and_type7_q25_shape_error_margins"
                ),
                "joint_positive_template_fraction": (
                    "fraction_templates_with_both_strictly_positive_margins"
                ),
            },
            "inference": {
                "unit": "matched_positive_control_prompt_template_label_pair",
                "influence_estimator": (
                    "within_template_leave_one_structure_label_out_jackknife_pseudovalue"
                ),
                "cell_statistic": "studentized_mean_rank_margin_pseudovalue",
                "method": "paired_sign_flip_max_statistic_familywise_error_control",
                "sign_key": (
                    "prompt_family_template_id_structure_label_shared_across_models_and_layers"
                ),
                "family": "all_20_model_layer_prompt_family_cells",
                "alternative": "positive_margin_one_sided",
                "familywise_alpha": FAMILYWISE_ALPHA,
                "resample_count": RESAMPLE_COUNT,
                "random_seed": RESAMPLE_SEED,
                "plus_one_pvalue_correction": True,
                "degenerate_standard_error_action": "fail_cell_closed",
            },
            "pocket_candidate_gate": {
                "all_conditions_required": True,
                "distance_rank_margin_minimum": RANK_MARGIN_THRESHOLD,
                "projection_shape_error_margin_minimum": SHAPE_ERROR_MARGIN_THRESHOLD,
                "cross_template_persistence_margin_minimum": (
                    PERSISTENCE_MARGIN_THRESHOLD
                ),
                "joint_positive_template_fraction_minimum": 0.75,
                "max_stat_adjusted_pvalue_maximum": FAMILYWISE_ALPHA,
                "missing_or_nonfinite_action": "fail_cell_closed",
            },
            "model_level_reporting": {
                "candidate_count": "passing_cells_out_of_10_per_model",
                "candidate_density": "candidate_count_divided_by_10",
                "family_replication": "distinct_prompt_families_with_any_passing_cell",
                "depth_replication": "distinct_depth_fractions_with_any_passing_cell",
                "continuous_distributions_reported_when_no_cell_passes": True,
                "410m_and_12b_cells_pooled": False,
            },
            "capacity_interpretation": {
                "capacity_conditioned_signal": (
                    "12b_minus_410m_candidate_density_at_least_0_20_and_12b_has_at_"
                    "least_2_families_and_both_depth_fractions_and_median_rank_margin_"
                    "difference_at_least_0_10_and_median_shape_margin_difference_at_least_0_05"
                ),
                "resolution_limited_signal": (
                    "both_12b_median_margin_differences_meet_effect_thresholds_but_"
                    "capacity_conditioned_signal_gate_fails"
                ),
                "no_12b_improvement": (
                    "both_12b_median_margin_differences_are_less_than_or_equal_to_zero"
                ),
                "mixed_or_inconclusive": "all_other_outcomes",
                "opportunity_surface_identifiability": (
                    "not_separately_identifiable_from_candidate_count_because_both_models_"
                    "have_the_same_10_cell_denominator_and_the_observer_uses_whole_residual_vectors"
                ),
                "mechanistic_or_causal_claim": "forbidden",
            },
        },
        "runner_contract": {
            "architecture": "parent_orchestrator_plus_one_fresh_child_process_per_model",
            "model_order": list(MODEL_KEYS),
            "child_process_concurrency": 1,
            "microbatch_size": 1,
            "deterministic_eval_mode": True,
            "sampling": "disabled",
            "local_files_only": True,
            "network_access": "forbidden",
            "forward_prompt_count_total": prompt_count_per_model * len(MODEL_KEYS),
            "condition_evaluation_count_total": prompt_count_per_model
            * 2
            * len(MODEL_KEYS),
            "selected_layers_only_copied_to_cpu_float32": True,
            "logits_retained": False,
            "raw_activations_persisted": False,
            "family_activations_released_after_aggregate": True,
            "child_must_exit_before_next_model": True,
            "partial_model_report_published_on_stop": True,
            "automatic_retry": "forbidden",
        },
        "resource_preflight_contract": {
            "physical_memory_source": "sysctl_hw_memsize",
            "available_memory_source": (
                "vm_stat_free_plus_inactive_plus_speculative_pages_times_page_size"
            ),
            "swap_used_source": "sysctl_vm_swapusage_used_bytes",
            "declared_model_weight_bytes_source": (
                "sum_regular_model_weight_files_in_exact_pinned_snapshot_without_loading_model"
            ),
            "preload_available_memory_minimum": (
                "ceil(1.35_times_declared_model_weight_bytes)_plus_8_GiB"
            ),
            "runtime_available_memory_floor_gib": 8,
            "swap_delta_from_child_preload_baseline_bytes_maximum": 0,
            "checks": [
                "before_child_start",
                "after_model_load",
                "before_each_prompt_family",
                "after_each_prompt_family",
                "after_child_exit",
            ],
            "post_child_exit_available_memory_minimum_fraction_of_preload": 0.9,
            "child_exit_required": True,
            "resource_failure_action": "abort_preserve_receipt_and_require_new_explicit_decision",
            "runner_preflight_reads_model_cache": False,
        },
        "output_contract": {
            "location": "outside_git",
            "package_files": [
                "capacity_jump_plan.json",
                "pythia410m_aggregate.json",
                "pythia12b_aggregate.json",
                "capacity_jump_summary.json",
                "capacity_jump_manifest.json",
            ],
            "aggregate_only": True,
            "prompt_text_persisted": False,
            "raw_activations_persisted": False,
            "raw_logits_persisted": False,
            "per_prompt_vectors_persisted": False,
            "jackknife_pseudovalues_persisted": False,
            "fixture_model_contract_and_output_sha256_required": True,
            "failure_or_abstention_preserved": True,
            "wandb_mode": "offline",
            "wandb_scalar_and_digest_only": True,
        },
        "execution_boundary": {
            "contract_only": True,
            "runner_implementation_complete": False,
            "model_cache_read": False,
            "hardware_memory_read": False,
            "model_load_authorized": False,
            "model_inference_authorized": False,
            "payload_generation_authorized": False,
            "metric_execution_authorized": False,
            "capacity_one_shot_authorized": False,
            "stage2g_role_reopened": False,
            "next_authorized_artifact": (
                "guarded_capacity_jump_runner_implementation_and_synthetic_conformance"
            ),
        },
        "limitations": [
            "the analysis uses exploratory shape error and must not be reported as formal PSE_v1 or PS_v1",
            "the opportunity-surface mechanism is not separately identifiable under the whole-vector equal-cell observer",
            "a 410M-to-12B contrast can detect a capacity-conditioned difference but cannot locate a scaling transition",
            "passing this contract does not authorize or execute either model",
        ],
    }


def _sentinel_max_stat_receipt() -> dict[str, Any]:
    cells = {
        "cell_a": {
            f"family_a|template_a|label_{index}": value
            for index, value in enumerate((0.18, 0.21, 0.16, 0.24, 0.19, 0.22))
        },
        "cell_b": {
            f"family_b|template_b|label_{index}": value
            for index, value in enumerate((0.02, -0.01, 0.01, 0.0, 0.03, -0.02))
        },
    }
    pvalues = max_stat_adjusted_pvalues(cells)
    return {
        "cell_ids": sorted(cells),
        "pvalues": pvalues,
        "strong_cell_has_smaller_adjusted_pvalue": pvalues["cell_a"] < pvalues["cell_b"],
        "resample_count": RESAMPLE_COUNT,
        "random_seed": RESAMPLE_SEED,
    }


def validate_capacity_jump_analysis_runner_contract(
    payload: dict[str, Any],
    *,
    repo_root: Path,
    preregistration: dict[str, Any],
    model_registry: dict[str, Any],
) -> dict[str, Any]:
    expected = build_capacity_jump_analysis_runner_contract(
        repo_root=repo_root,
        preregistration=preregistration,
        model_registry=model_registry,
    )
    errors: list[str] = []
    prohibited = PROHIBITED_RESULT_OR_PAYLOAD_FIELDS.intersection(
        _iter_field_names(payload)
    )
    if prohibited:
        errors.append("capacity_analysis_runner_contains_result_or_payload_fields")
    boundary = payload.get("execution_boundary")
    if not isinstance(boundary, dict) or any(
        boundary.get(key) is not False
        for key in (
            "runner_implementation_complete",
            "model_cache_read",
            "hardware_memory_read",
            "model_load_authorized",
            "model_inference_authorized",
            "payload_generation_authorized",
            "metric_execution_authorized",
            "capacity_one_shot_authorized",
            "stage2g_role_reopened",
        )
    ):
        errors.append("capacity_analysis_runner_execution_boundary_mismatch")
    if payload.get("analysis_contract") != expected["analysis_contract"]:
        errors.append("capacity_analysis_contract_mismatch")
    if payload.get("runner_contract") != expected["runner_contract"]:
        errors.append("capacity_runner_contract_mismatch")
    if payload.get("resource_preflight_contract") != expected[
        "resource_preflight_contract"
    ]:
        errors.append("capacity_resource_preflight_contract_mismatch")
    if payload != expected:
        errors.append("capacity_analysis_runner_does_not_match_frozen_builder")
    digest = canonical_json_sha256(payload)
    if digest != CONTRACT_CANONICAL_SHA256:
        errors.append("capacity_analysis_runner_canonical_sha256_mismatch")
    sentinel = _sentinel_max_stat_receipt()
    if sentinel["strong_cell_has_smaller_adjusted_pvalue"] is not True:
        errors.append("capacity_max_stat_sentinel_failed")
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": errors,
        "analysis_runner_contract_id": payload.get("analysis_runner_contract_id"),
        "canonical_sha256": digest,
        "prompt_fixture_pair_count": len(PROMPT_CONTROL_PAIRS),
        "max_stat_sentinel": sentinel,
        "stage2g_support_read": False,
        "model_cache_read": False,
        "hardware_memory_read": False,
        "model_inference_used": False,
        "payload_generated": False,
        "execution_authorized": False,
        "next_step": expected["execution_boundary"]["next_authorized_artifact"],
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate the payload-free capacity-jump analysis-and-runner contract."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--contract", type=Path, default=CONTRACT_PATH)
    parser.add_argument("--preregistration", type=Path, default=PREREGISTRATION_PATH)
    parser.add_argument("--model-registry", type=Path, default=MODEL_REGISTRY_PATH)
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    try:
        report = validate_capacity_jump_analysis_runner_contract(
            load_json_object(root / args.contract),
            repo_root=root,
            preregistration=load_json_object(root / args.preregistration),
            model_registry=load_json_object(root / args.model_registry),
        )
    except (OSError, ValueError) as exc:
        report = {
            "schema_version": VALIDATION_SCHEMA_VERSION,
            "valid": False,
            "errors": [str(exc)],
            "stage2g_support_read": False,
            "model_cache_read": False,
            "hardware_memory_read": False,
            "model_inference_used": False,
            "payload_generated": False,
            "execution_authorized": False,
        }
    emit_validation_result(report)


if __name__ == "__main__":
    main()
