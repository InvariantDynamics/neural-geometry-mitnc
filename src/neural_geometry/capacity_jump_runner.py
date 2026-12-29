from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import multiprocessing
import os
import importlib.metadata
import platform
import queue as queue_module
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from neural_geometry.artifact_io import (
    assert_path_outside_repo,
    canonical_json_sha256,
    load_json_object,
    write_json_object,
)
from neural_geometry.capacity_jump_analysis_runner_contract import (
    CONTRACT_CANONICAL_SHA256,
    CONTRACT_ID,
    CONTRACT_PATH,
    FAMILYWISE_ALPHA,
    LAYER_INDICES,
    MODEL_KEYS,
    MODEL_REGISTRY_PATH,
    PREREGISTRATION_PATH,
    PROMPT_CONTROL_PAIRS,
    PROMPT_SET_ROOT,
    RESAMPLE_COUNT,
    RESAMPLE_SEED,
    exploratory_shape_error,
    jackknife_pseudovalues,
    max_stat_adjusted_pvalues,
    summarize_template_contrasts,
    template_contrast,
    validate_capacity_jump_analysis_runner_contract,
)
from neural_geometry.capacity_jump_asset_binding import (
    CONTRACT_CANONICAL_SHA256 as ASSET_BINDING_CONTRACT_SHA256,
    CONTRACT_ID as ASSET_BINDING_CONTRACT_ID,
    CONTRACT_PATH as ASSET_BINDING_CONTRACT_PATH,
    require_real_snapshot_asset_attestation_integration,
    validate_capacity_jump_asset_binding_contract,
)
from neural_geometry.capacity_jump_cell_universe_amendment import (
    AMENDMENT_CANONICAL_SHA256 as CELL_UNIVERSE_AMENDMENT_SHA256,
    AMENDMENT_ID as CELL_UNIVERSE_AMENDMENT_ID,
    AMENDMENT_PATH as CELL_UNIVERSE_AMENDMENT_PATH,
    INFERENTIAL_CELLS_PER_MODEL,
    INFERENTIAL_CELLS_TOTAL,
    validate_capacity_jump_cell_universe_amendment,
)
from neural_geometry.capacity_jump_resource_readiness import (
    AMENDMENT_CANONICAL_SHA256,
    AMENDMENT_ID,
    AMENDMENT_PATH,
    LOAD_CALIBRATION_FILENAME,
    MODEL_WEIGHT_CONTRACT,
    validate_load_calibration_package,
    validate_resource_readiness_amendment,
    validate_snapshot_against_weight_contract,
)
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.structure_recovery import spearman_correlation


PREFLIGHT_SCHEMA_VERSION = "sno.neural_geometry_capacity_jump_runner_preflight.v1"
SYNTHETIC_PACKAGE_SCHEMA_VERSION = (
    "sno.neural_geometry_capacity_jump_synthetic_conformance_package.v1"
)
SYNTHETIC_VALIDATION_SCHEMA_VERSION = (
    "sno.neural_geometry_capacity_jump_synthetic_conformance_validation.v1"
)
LIVE_SUMMARY_SCHEMA_VERSION = "sno.neural_geometry_capacity_jump_summary.v1"
RUNNER_IMPLEMENTATION_ID = "neural_geometry_capacity_jump_guarded_runner_v1"
RUNNER_EVIDENCE_CLASS = "CAPACITY_JUMP_GUARDED_RUNNER_SOFTWARE_PREFLIGHT"
RUNNER_CLAIM_CLASSIFICATION = (
    "runner_preflight_and_synthetic_conformance_not_model_or_scientific_evidence"
)
SYNTHETIC_EVIDENCE_CLASS = "SYNTHETIC_ONLY_CAPACITY_JUMP_RUNNER_CONFORMANCE"
AUTHORIZATION_FLAG = "--authorize-capacity-jump-one-shot"
GIB = 1024**3

PLAN_FILENAME = "capacity_jump_plan.json"
MODEL_FILENAMES = {
    "pythia410m": "pythia410m_aggregate.json",
    "pythia12b": "pythia12b_aggregate.json",
}
SUMMARY_FILENAME = "capacity_jump_summary.json"
MANIFEST_FILENAME = "capacity_jump_manifest.json"
EXPECTED_PACKAGE_FILES = {
    PLAN_FILENAME,
    *MODEL_FILENAMES.values(),
    SUMMARY_FILENAME,
    MANIFEST_FILENAME,
}

RUNNER_CONFIGURATION: dict[str, Any] = {
    "runner_implementation_id": RUNNER_IMPLEMENTATION_ID,
    "analysis_runner_contract_id": CONTRACT_ID,
    "analysis_runner_contract_sha256": CONTRACT_CANONICAL_SHA256,
    "cell_universe_amendment_id": CELL_UNIVERSE_AMENDMENT_ID,
    "cell_universe_amendment_sha256": CELL_UNIVERSE_AMENDMENT_SHA256,
    "asset_binding_contract_id": ASSET_BINDING_CONTRACT_ID,
    "asset_binding_contract_sha256": ASSET_BINDING_CONTRACT_SHA256,
    "model_order": list(MODEL_KEYS),
    "layer_indices": {key: list(value) for key, value in LAYER_INDICES.items()},
    "prompt_pair_count": len(PROMPT_CONTROL_PAIRS),
    "forward_prompt_count_per_model": 174,
    "condition_evaluation_count_per_model": 348,
    "cell_count": INFERENTIAL_CELLS_TOTAL,
    "cell_count_semantics": "matched_inferential_model_layer_prompt_family_cells",
    "inferential_cell_count_per_model": INFERENTIAL_CELLS_PER_MODEL,
    "distance": "centered_pairwise_cosine_distance",
    "live_resample_count": RESAMPLE_COUNT,
    "live_resample_seed": RESAMPLE_SEED,
    "familywise_alpha": FAMILYWISE_ALPHA,
    "resource_amendment_id": AMENDMENT_ID,
    "resource_amendment_sha256": AMENDMENT_CANONICAL_SHA256,
    "passing_load_calibration_package_required": True,
    "real_snapshot_asset_attestation_required": True,
    "microbatch_size": 1,
    "child_process_concurrency": 1,
    "model_cache_access_requires_authorization": True,
    "hardware_memory_access_requires_authorization": True,
    "model_load_requires_authorization": True,
    "synthetic_conformance_authorized": True,
    "synthetic_conformance_resample_count": 512,
}

PROHIBITED_AGGREGATE_FIELDS = {
    "activation",
    "activations",
    "hidden_state",
    "hidden_states",
    "logit",
    "logits",
    "prompt_text",
    "raw_payload",
    "per_prompt_vector",
    "jackknife_pseudovalues",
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


def _safe_float(value: object, *, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ValueError(f"{field} must be numeric")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{field} must be finite")
    return number


def centered_cosine_distance_vector(vectors: Sequence[Sequence[float]]) -> list[float]:
    matrix = np.asarray(vectors, dtype=np.float64)
    if matrix.ndim != 2 or matrix.shape[0] < 4 or matrix.shape[1] < 2:
        raise ValueError("centered cosine geometry requires at least four vectors in two dimensions")
    if not np.isfinite(matrix).all():
        raise ValueError("activation vectors must be finite")
    centered = matrix - matrix.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(centered, axis=1)
    if not np.isfinite(norms).all() or np.any(norms <= 1e-12):
        raise ValueError("centered activation vectors require positive finite norms")
    normalized = centered / norms[:, None]
    distances: list[float] = []
    for left in range(len(normalized)):
        for right in range(left + 1, len(normalized)):
            value = 1.0 - float(np.dot(normalized[left], normalized[right]))
            distances.append(max(0.0, min(2.0, value)))
    return distances


def graph_distance_vector(indices: Sequence[int], structure: Mapping[str, Any]) -> list[float]:
    if len(set(indices)) != len(indices):
        raise ValueError("structure indices must be unique within a template")
    structure_type = structure.get("type")
    distances: list[float] = []
    for left in range(len(indices)):
        for right in range(left + 1, len(indices)):
            distance = abs(int(indices[left]) - int(indices[right]))
            if structure_type == "cycle":
                cycle_size = int(structure.get("cycle_size"))
                distance = min(distance, cycle_size - distance)
            elif structure_type != "line":
                raise ValueError(f"unsupported capacity structure type: {structure_type!r}")
            distances.append(float(distance))
    return distances


def _template_rows(
    positive: dict[str, Any], control: dict[str, Any], template_id: str
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    positive_rows = [row for row in positive["prompts"] if row["template_id"] == template_id]
    control_rows = [row for row in control["prompts"] if row["template_id"] == template_id]
    if [row["label"] for row in positive_rows] != [row["label"] for row in control_rows]:
        raise ValueError("template positive/control label order mismatch")
    return positive_rows, control_rows


def analyze_family_layer(
    *,
    model_key: str,
    layer_index: int,
    positive: dict[str, Any],
    control: dict[str, Any],
    prompt_vectors: Mapping[str, Sequence[float]],
) -> tuple[dict[str, Any], dict[str, float]]:
    if model_key not in MODEL_KEYS or layer_index not in LAYER_INDICES[model_key]:
        raise ValueError("capacity cell model or layer is outside the frozen contract")
    if set(prompt_vectors) != {row["prompt_id"] for row in positive["prompts"]}:
        raise ValueError("capacity cell prompt-vector identity mismatch")
    structure = positive["structure"]
    index_field = structure["index_field"]
    template_ids = sorted({row["template_id"] for row in positive["prompts"]})
    template_summaries: list[dict[str, Any]] = []
    pseudovalues: dict[str, float] = {}
    for template_id in template_ids:
        positive_rows, control_rows = _template_rows(positive, control, template_id)
        vectors = [prompt_vectors[row["prompt_id"]] for row in positive_rows]
        positive_indices = [int(row[index_field]) for row in positive_rows]
        control_indices = [int(row[index_field]) for row in control_rows]
        observed = centered_cosine_distance_vector(vectors)
        full = template_contrast(
            positive_expected_distances=graph_distance_vector(positive_indices, structure),
            control_expected_distances=graph_distance_vector(control_indices, structure),
            observed_distances=observed,
        )
        leave_one_out_rank_margins: list[float] = []
        for omitted in range(len(vectors)):
            retained = [index for index in range(len(vectors)) if index != omitted]
            omission = template_contrast(
                positive_expected_distances=graph_distance_vector(
                    [positive_indices[index] for index in retained], structure
                ),
                control_expected_distances=graph_distance_vector(
                    [control_indices[index] for index in retained], structure
                ),
                observed_distances=centered_cosine_distance_vector(
                    [vectors[index] for index in retained]
                ),
            )
            leave_one_out_rank_margins.append(omission["distance_rank_margin"])
        template_pseudovalues = jackknife_pseudovalues(
            full["distance_rank_margin"], leave_one_out_rank_margins
        )
        for row, value in zip(positive_rows, template_pseudovalues, strict=True):
            unit_id = f"{positive['prompt_set_id']}|{template_id}|{row['label']}"
            pseudovalues[unit_id] = float(value)
        template_summaries.append(
            {
                "template_id": template_id,
                "structure_label_count": len(vectors),
                **{key: round(float(value), 12) for key, value in full.items()},
            }
        )
    aggregate = summarize_template_contrasts(template_summaries)
    depth_fraction = 0.5 if layer_index == LAYER_INDICES[model_key][0] else 1.0
    cell_id = f"{model_key}|{depth_fraction:.1f}|{positive['prompt_set_id']}"
    return (
        {
            "cell_id": cell_id,
            "model_key": model_key,
            "layer_index": layer_index,
            "depth_fraction": depth_fraction,
            "prompt_family_id": positive["prompt_set_id"],
            "control_prompt_set_id": control["prompt_set_id"],
            "template_count": len(template_ids),
            "template_summaries": template_summaries,
            "distance_rank_margin": round(aggregate["distance_rank_margin"], 12),
            "projection_shape_error_margin": round(
                aggregate["projection_shape_error_margin"], 12
            ),
            "cross_template_persistence_margin": round(
                aggregate["cross_template_persistence_margin"], 12
            ),
            "joint_positive_template_fraction": round(
                aggregate["joint_positive_template_fraction"], 12
            ),
            "exploratory_shape_metric_is_formal_PSE_v1": False,
        },
        pseudovalues,
    )


def apply_cell_gates(
    cells: Sequence[dict[str, Any]], adjusted_pvalues: Mapping[str, float]
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for source in cells:
        cell = dict(source)
        pvalue = _safe_float(adjusted_pvalues.get(cell["cell_id"]), field="adjusted_pvalue")
        conditions = {
            "distance_rank_margin": cell["distance_rank_margin"] >= 0.10,
            "projection_shape_error_margin": cell["projection_shape_error_margin"] >= 0.05,
            "cross_template_persistence_margin": (
                cell["cross_template_persistence_margin"] >= 0.025
            ),
            "joint_positive_template_fraction": (
                cell["joint_positive_template_fraction"] >= 0.75
            ),
            "max_stat_adjusted_pvalue": pvalue <= FAMILYWISE_ALPHA,
        }
        cell["max_stat_adjusted_pvalue"] = round(pvalue, 12)
        cell["gate_conditions"] = conditions
        cell["pocket_candidate"] = all(conditions.values())
        output.append(cell)
    return output


def _median(values: Sequence[float]) -> float:
    return float(np.median(np.asarray(values, dtype=np.float64)))


def summarize_models_and_capacity(cells: Sequence[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    model_aggregates: dict[str, Any] = {}
    for model_key in MODEL_KEYS:
        selected = [cell for cell in cells if cell["model_key"] == model_key]
        if len(selected) != 10:
            raise ValueError("capacity aggregate requires exactly ten cells per model")
        passing = [cell for cell in selected if cell["pocket_candidate"]]
        model_aggregates[model_key] = {
            "schema_version": "sno.neural_geometry_capacity_jump_model_aggregate.v1",
            "model_key": model_key,
            "evidence_class": "EXPLORATORY_CAPACITY_JUMP_AGGREGATE",
            "claim_classification": "model_aggregate_not_pocket_or_scientific_evidence",
            "cell_count": len(selected),
            "candidate_count": len(passing),
            "candidate_density": len(passing) / len(selected),
            "family_replication_count": len({cell["prompt_family_id"] for cell in passing}),
            "depth_replication_count": len({cell["depth_fraction"] for cell in passing}),
            "median_distance_rank_margin": _median(
                [cell["distance_rank_margin"] for cell in selected]
            ),
            "median_projection_shape_error_margin": _median(
                [cell["projection_shape_error_margin"] for cell in selected]
            ),
            "cells": sorted(selected, key=lambda item: item["cell_id"]),
            "raw_activations_persisted": False,
            "raw_logits_persisted": False,
            "jackknife_pseudovalues_persisted": False,
            "scientific_claim_ready": False,
        }
    small = model_aggregates["pythia410m"]
    large = model_aggregates["pythia12b"]
    density_difference = large["candidate_density"] - small["candidate_density"]
    rank_difference = (
        large["median_distance_rank_margin"] - small["median_distance_rank_margin"]
    )
    shape_difference = (
        large["median_projection_shape_error_margin"]
        - small["median_projection_shape_error_margin"]
    )
    capacity_signal = (
        density_difference >= 0.20
        and large["family_replication_count"] >= 2
        and large["depth_replication_count"] == 2
        and rank_difference >= 0.10
        and shape_difference >= 0.05
    )
    if capacity_signal:
        outcome = "CAPACITY_CONDITIONED_SIGNAL"
    elif rank_difference >= 0.10 and shape_difference >= 0.05:
        outcome = "RESOLUTION_LIMITED_SIGNAL"
    elif rank_difference <= 0.0 and shape_difference <= 0.0:
        outcome = "NO_12B_IMPROVEMENT"
    else:
        outcome = "MIXED_OR_INCONCLUSIVE"
    comparison = {
        "candidate_density_difference_12b_minus_410m": round(density_difference, 12),
        "median_distance_rank_margin_difference_12b_minus_410m": round(
            rank_difference, 12
        ),
        "median_projection_shape_error_margin_difference_12b_minus_410m": round(
            shape_difference, 12
        ),
        "outcome": outcome,
        "capacity_conditioned_signal_gate_passed": capacity_signal,
        "opportunity_surface_separately_identifiable": False,
        "mechanistic_or_causal_claim_authorized": False,
    }
    return model_aggregates, comparison


def _deterministic_noise(key: str, dimension: int) -> np.ndarray:
    seed = int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:16], 16)
    return np.random.default_rng(seed).normal(size=dimension)


def synthetic_vectors_for_fixture(
    positive: dict[str, Any], *, model_key: str, layer_index: int
) -> dict[str, list[float]]:
    structure = positive["structure"]
    index_field = structure["index_field"]
    label_count = len({row["label"] for row in positive["prompts"]})
    if model_key == "pythia12b":
        noise_scale = 0.015 if layer_index == LAYER_INDICES[model_key][1] else 0.025
    else:
        noise_scale = 1.8 if layer_index == LAYER_INDICES[model_key][0] else 1.4
    vectors: dict[str, list[float]] = {}
    for row in positive["prompts"]:
        index = int(row[index_field])
        if structure["type"] == "cycle":
            theta = 2.0 * math.pi * index / label_count
        else:
            theta = -1.2 + 2.4 * index / (label_count - 1)
        base = np.asarray(
            [
                math.cos(theta),
                math.sin(theta),
                0.3 * math.cos(2.0 * theta),
                0.3 * math.sin(2.0 * theta),
                0.15 * math.cos(3.0 * theta),
                0.15 * math.sin(3.0 * theta),
                0.05 * index,
                0.02 * index * index,
            ],
            dtype=np.float64,
        )
        noise = _deterministic_noise(
            f"{model_key}|{layer_index}|{positive['prompt_set_id']}|{row['prompt_id']}",
            len(base),
        )
        vectors[row["prompt_id"]] = (base + noise_scale * noise).tolist()
    return vectors


def _load_prompt_pair(repo_root: Path, positive_id: str, control_id: str) -> tuple[dict[str, Any], dict[str, Any]]:
    return (
        load_json_object(repo_root / PROMPT_SET_ROOT / f"{positive_id}.json"),
        load_json_object(repo_root / PROMPT_SET_ROOT / f"{control_id}.json"),
    )


def build_synthetic_conformance(repo_root: Path) -> dict[str, Any]:
    cells: list[dict[str, Any]] = []
    all_pseudovalues: dict[str, dict[str, float]] = {}
    for model_key in MODEL_KEYS:
        for layer_index in LAYER_INDICES[model_key]:
            for positive_id, control_id in PROMPT_CONTROL_PAIRS:
                positive, control = _load_prompt_pair(repo_root, positive_id, control_id)
                cell, pseudovalues = analyze_family_layer(
                    model_key=model_key,
                    layer_index=layer_index,
                    positive=positive,
                    control=control,
                    prompt_vectors=synthetic_vectors_for_fixture(
                        positive, model_key=model_key, layer_index=layer_index
                    ),
                )
                cells.append(cell)
                all_pseudovalues[cell["cell_id"]] = pseudovalues
    adjusted = max_stat_adjusted_pvalues(
        all_pseudovalues,
        resample_count=RUNNER_CONFIGURATION["synthetic_conformance_resample_count"],
        seed=RESAMPLE_SEED,
    )
    gated_cells = apply_cell_gates(cells, adjusted)
    model_aggregates, comparison = summarize_models_and_capacity(gated_cells)
    checks = {
        "exact_cell_count": len(gated_cells) == 20,
        "exact_model_cell_counts": all(
            model_aggregates[key]["cell_count"] == 10 for key in MODEL_KEYS
        ),
        "12b_rank_margin_exceeds_410m": (
            model_aggregates["pythia12b"]["median_distance_rank_margin"]
            > model_aggregates["pythia410m"]["median_distance_rank_margin"]
        ),
        "12b_shape_margin_exceeds_410m": (
            model_aggregates["pythia12b"]["median_projection_shape_error_margin"]
            > model_aggregates["pythia410m"]["median_projection_shape_error_margin"]
        ),
        "aggregate_contains_no_prohibited_payload_fields": not bool(
            PROHIBITED_AGGREGATE_FIELDS.intersection(
                _iter_field_names({"models": model_aggregates, "comparison": comparison})
            )
        ),
    }
    return {
        "schema_version": SYNTHETIC_PACKAGE_SCHEMA_VERSION,
        "evidence_class": SYNTHETIC_EVIDENCE_CLASS,
        "claim_classification": RUNNER_CLAIM_CLASSIFICATION,
        "runner_implementation_id": RUNNER_IMPLEMENTATION_ID,
        "runner_configuration_canonical_sha256": canonical_json_sha256(
            RUNNER_CONFIGURATION
        ),
        "analysis_runner_contract_id": CONTRACT_ID,
        "analysis_runner_contract_sha256": CONTRACT_CANONICAL_SHA256,
        "cell_universe_amendment_id": CELL_UNIVERSE_AMENDMENT_ID,
        "cell_universe_amendment_sha256": CELL_UNIVERSE_AMENDMENT_SHA256,
        "asset_binding_contract_id": ASSET_BINDING_CONTRACT_ID,
        "asset_binding_contract_sha256": ASSET_BINDING_CONTRACT_SHA256,
        "resource_amendment_id": AMENDMENT_ID,
        "resource_amendment_sha256": AMENDMENT_CANONICAL_SHA256,
        "synthetic_only": True,
        "synthetic_activation_dimension": 8,
        "synthetic_resample_count": RUNNER_CONFIGURATION[
            "synthetic_conformance_resample_count"
        ],
        "model_aggregates": model_aggregates,
        "comparison": comparison,
        "checks": checks,
        "all_checks_passed": all(checks.values()),
        "scientific_gate_evaluated": False,
        "model_cache_or_weights_accessed": False,
        "hardware_memory_accessed": False,
        "model_loaded": False,
        "model_inference_used": False,
        "stage2g_support_read": False,
        "raw_activations_persisted": False,
        "raw_logits_persisted": False,
        "jackknife_pseudovalues_persisted": False,
        "capacity_one_shot_authorized": False,
        "scientific_claim_ready": False,
    }


def build_runner_preflight(
    *,
    repo_root: Path,
    contract: dict[str, Any],
    preregistration: dict[str, Any],
    model_registry: dict[str, Any],
    cell_universe_amendment: dict[str, Any] | None = None,
    resource_amendment: dict[str, Any] | None = None,
    asset_binding_contract: dict[str, Any] | None = None,
) -> dict[str, Any]:
    contract_validation = validate_capacity_jump_analysis_runner_contract(
        contract,
        repo_root=repo_root,
        preregistration=preregistration,
        model_registry=model_registry,
    )
    synthetic = build_synthetic_conformance(repo_root)
    cell_amendment = (
        load_json_object(repo_root / CELL_UNIVERSE_AMENDMENT_PATH)
        if cell_universe_amendment is None
        else cell_universe_amendment
    )
    cell_amendment_validation = validate_capacity_jump_cell_universe_amendment(
        cell_amendment,
        preregistration=preregistration,
        analysis_contract=contract,
    )
    amendment = (
        load_json_object(repo_root / AMENDMENT_PATH)
        if resource_amendment is None
        else resource_amendment
    )
    amendment_validation = validate_resource_readiness_amendment(
        amendment,
        analysis_contract=contract,
        preregistration=preregistration,
        model_registry=model_registry,
    )
    asset_contract = (
        load_json_object(repo_root / ASSET_BINDING_CONTRACT_PATH)
        if asset_binding_contract is None
        else asset_binding_contract
    )
    try:
        asset_contract_validation = validate_capacity_jump_asset_binding_contract(
            asset_contract,
            preregistration=preregistration,
            analysis_contract=contract,
            resource_amendment=amendment,
            cell_amendment=cell_amendment,
        )
    except (TypeError, ValueError) as exc:
        asset_contract_validation = {
            "valid": False,
            "errors": [
                "asset_binding_upstream_validation_error:"
                f"{type(exc).__name__}:{exc}"
            ],
        }
    errors = [f"contract:{error}" for error in contract_validation["errors"]]
    errors.extend(
        f"cell_universe_amendment:{error}"
        for error in cell_amendment_validation["errors"]
    )
    errors.extend(
        f"resource_amendment:{error}" for error in amendment_validation["errors"]
    )
    errors.extend(
        f"asset_binding_contract:{error}"
        for error in asset_contract_validation["errors"]
    )
    if synthetic["all_checks_passed"] is not True:
        errors.append("synthetic_conformance_failed")
    return {
        "schema_version": PREFLIGHT_SCHEMA_VERSION,
        "evidence_class": RUNNER_EVIDENCE_CLASS,
        "claim_classification": RUNNER_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": errors,
        "runner_implementation_id": RUNNER_IMPLEMENTATION_ID,
        "runner_configuration_canonical_sha256": canonical_json_sha256(
            RUNNER_CONFIGURATION
        ),
        "analysis_runner_contract_valid": contract_validation["valid"],
        "cell_universe_amendment_valid": cell_amendment_validation["valid"],
        "cell_universe_amendment_id": CELL_UNIVERSE_AMENDMENT_ID,
        "cell_universe_amendment_sha256": CELL_UNIVERSE_AMENDMENT_SHA256,
        "asset_binding_contract_valid": asset_contract_validation["valid"],
        "asset_binding_contract_id": ASSET_BINDING_CONTRACT_ID,
        "asset_binding_contract_sha256": ASSET_BINDING_CONTRACT_SHA256,
        "resource_readiness_amendment_valid": amendment_validation["valid"],
        "resource_readiness_amendment_id": AMENDMENT_ID,
        "resource_readiness_amendment_sha256": AMENDMENT_CANONICAL_SHA256,
        "synthetic_conformance_valid": synthetic["all_checks_passed"],
        "synthetic_cell_count": sum(
            aggregate["cell_count"] for aggregate in synthetic["model_aggregates"].values()
        ),
        "required_authorization_flag": AUTHORIZATION_FLAG,
        "runner_implementation_complete": not errors,
        "model_cache_read": False,
        "hardware_memory_read": False,
        "model_loaded": False,
        "model_inference_used": False,
        "payload_generated": False,
        "capacity_one_shot_authorized": False,
        "stage2g_support_read": False,
        "stage2g_role_reopened": False,
        "scientific_claim_ready": False,
        "load_calibration_package_bound": False,
        "load_calibration_authorized": False,
        "real_snapshot_asset_attestation_bound": False,
        "live_execution_ready": False,
        "next_step": "separate_authority_bearing_real_snapshot_asset_attestation",
    }


def _build_synthetic_package_payloads(repo_root: Path) -> dict[str, dict[str, Any]]:
    synthetic = build_synthetic_conformance(repo_root)
    plan = {
        "schema_version": "sno.neural_geometry_capacity_jump_synthetic_plan.v1",
        "evidence_class": SYNTHETIC_EVIDENCE_CLASS,
        "runner_implementation_id": RUNNER_IMPLEMENTATION_ID,
        "analysis_runner_contract_id": CONTRACT_ID,
        "analysis_runner_contract_sha256": CONTRACT_CANONICAL_SHA256,
        "cell_universe_amendment_id": CELL_UNIVERSE_AMENDMENT_ID,
        "cell_universe_amendment_sha256": CELL_UNIVERSE_AMENDMENT_SHA256,
        "asset_binding_contract_id": ASSET_BINDING_CONTRACT_ID,
        "asset_binding_contract_sha256": ASSET_BINDING_CONTRACT_SHA256,
        "resource_amendment_id": AMENDMENT_ID,
        "resource_amendment_sha256": AMENDMENT_CANONICAL_SHA256,
        "model_keys_are_synthetic_namespaces_only": list(MODEL_KEYS),
        "cell_count": 20,
        "synthetic_resample_count": RUNNER_CONFIGURATION[
            "synthetic_conformance_resample_count"
        ],
        "model_cache_or_weights_accessed": False,
        "hardware_memory_accessed": False,
        "model_execution_authorized": False,
    }
    model_payloads = {
        key: {
            **synthetic["model_aggregates"][key],
            "evidence_class": SYNTHETIC_EVIDENCE_CLASS,
            "model_key_is_synthetic_namespace_only": True,
        }
        for key in MODEL_KEYS
    }
    summary = {
        key: value
        for key, value in synthetic.items()
        if key != "model_aggregates"
    }
    summary["model_aggregate_files"] = dict(MODEL_FILENAMES)
    return {
        PLAN_FILENAME: plan,
        MODEL_FILENAMES["pythia410m"]: model_payloads["pythia410m"],
        MODEL_FILENAMES["pythia12b"]: model_payloads["pythia12b"],
        SUMMARY_FILENAME: summary,
    }


def _manifest_for_directory(
    directory: Path,
    *,
    synthetic_only: bool,
    package_id: str,
    model_cache_or_weights_accessed: bool | None = None,
    hardware_memory_accessed: bool | None = None,
) -> dict[str, Any]:
    files = []
    for filename in sorted(EXPECTED_PACKAGE_FILES - {MANIFEST_FILENAME}):
        path = directory / filename
        files.append(
            {"path": filename, "sha256": _sha256_file(path), "size_bytes": path.stat().st_size}
        )
    return {
        "schema_version": "sno.neural_geometry.capacity_jump_manifest.v1",
        "package_id": package_id,
        "runner_implementation_id": RUNNER_IMPLEMENTATION_ID,
        "runner_configuration_canonical_sha256": canonical_json_sha256(
            RUNNER_CONFIGURATION
        ),
        "analysis_runner_contract_id": CONTRACT_ID,
        "analysis_runner_contract_sha256": CONTRACT_CANONICAL_SHA256,
        "cell_universe_amendment_id": CELL_UNIVERSE_AMENDMENT_ID,
        "cell_universe_amendment_sha256": CELL_UNIVERSE_AMENDMENT_SHA256,
        "asset_binding_contract_id": ASSET_BINDING_CONTRACT_ID,
        "asset_binding_contract_sha256": ASSET_BINDING_CONTRACT_SHA256,
        "resource_amendment_id": AMENDMENT_ID,
        "resource_amendment_sha256": AMENDMENT_CANONICAL_SHA256,
        "exact_file_set": sorted(EXPECTED_PACKAGE_FILES),
        "files": files,
        "synthetic_only": synthetic_only,
        "atomic_publish": True,
        "manifest_written_last": True,
        "model_cache_or_weights_accessed": (
            not synthetic_only
            if model_cache_or_weights_accessed is None
            else model_cache_or_weights_accessed
        ),
        "hardware_memory_accessed": (
            not synthetic_only
            if hardware_memory_accessed is None
            else hardware_memory_accessed
        ),
        "capacity_one_shot_authorized": False if synthetic_only else True,
        "scientific_claim_ready": False,
    }


def write_synthetic_conformance_package(
    *, repo_root: Path, output_dir: Path
) -> Path:
    resolved_output = output_dir.expanduser().resolve()
    assert_path_outside_repo(resolved_output, repo_root.resolve())
    if resolved_output.exists():
        raise FileExistsError(f"refuse to overwrite output directory: {resolved_output}")
    package_id = "capacity_jump_synthetic_" + canonical_json_sha256(
        {"contract": CONTRACT_CANONICAL_SHA256, "runner": RUNNER_CONFIGURATION}
    )[:20]
    staging = Path(
        tempfile.mkdtemp(prefix=f".{resolved_output.name}.staging-", dir=resolved_output.parent)
    )
    try:
        for filename, payload in _build_synthetic_package_payloads(repo_root).items():
            write_json_object(staging / filename, payload)
        write_json_object(
            staging / MANIFEST_FILENAME,
            _manifest_for_directory(staging, synthetic_only=True, package_id=package_id),
        )
        validation = validate_synthetic_conformance_package(
            package_dir=staging, repo_root=repo_root
        )
        if validation["valid"] is not True:
            raise ValueError("synthetic capacity package failed producer validation")
        os.replace(staging, resolved_output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return resolved_output


def validate_synthetic_conformance_package(
    *, package_dir: Path, repo_root: Path
) -> dict[str, Any]:
    errors: list[str] = []
    directory = package_dir.expanduser().resolve()
    try:
        assert_path_outside_repo(directory, repo_root.resolve())
    except RuntimeError:
        errors.append("package_must_be_outside_repo")
    if package_dir.is_symlink() or not directory.is_dir():
        errors.append("package_missing_or_symlinked")
    elif any(path.is_symlink() for path in directory.rglob("*")):
        errors.append("package_contains_symlink")
    observed_files = (
        {path.name for path in directory.iterdir() if path.is_file()}
        if directory.is_dir()
        else set()
    )
    if observed_files != EXPECTED_PACKAGE_FILES:
        errors.append("package_file_set_mismatch")
    expected_payloads = _build_synthetic_package_payloads(repo_root)
    for filename, expected in expected_payloads.items():
        try:
            observed = load_json_object(directory / filename)
            if observed != expected:
                errors.append(f"deterministic_replay_mismatch:{filename}")
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"package_load_error:{filename}:{type(exc).__name__}")
    if not errors:
        manifest = load_json_object(directory / MANIFEST_FILENAME)
        package_id = "capacity_jump_synthetic_" + canonical_json_sha256(
            {"contract": CONTRACT_CANONICAL_SHA256, "runner": RUNNER_CONFIGURATION}
        )[:20]
        expected_manifest = _manifest_for_directory(
            directory, synthetic_only=True, package_id=package_id
        )
        if manifest != expected_manifest:
            errors.append("package_manifest_mismatch")
    return {
        "schema_version": SYNTHETIC_VALIDATION_SCHEMA_VERSION,
        "evidence_class": SYNTHETIC_EVIDENCE_CLASS,
        "claim_classification": RUNNER_CLAIM_CLASSIFICATION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "package_dir": str(directory),
        "runner_implementation_id": RUNNER_IMPLEMENTATION_ID,
        "synthetic_only": True,
        "model_cache_or_weights_accessed": False,
        "hardware_memory_accessed": False,
        "model_loaded": False,
        "model_inference_used": False,
        "capacity_one_shot_authorized": False,
        "scientific_claim_ready": False,
    }


_VM_PAGE_SIZE_PATTERN = re.compile(r"page size of\s+(\d+)\s+bytes", re.IGNORECASE)
_VM_PAGE_PATTERN = re.compile(r"^Pages\s+(free|inactive|speculative):\s+(\d+)\.", re.MULTILINE)
_SWAP_USED_PATTERN = re.compile(r"\bused\s*=\s*([0-9.]+)([KMGTP])", re.IGNORECASE)


def parse_vm_stat_available_bytes(output: str) -> int:
    page_match = _VM_PAGE_SIZE_PATTERN.search(output)
    if page_match is None:
        raise ValueError("vm_stat page size missing")
    page_size = int(page_match.group(1))
    pages = {name: int(value) for name, value in _VM_PAGE_PATTERN.findall(output)}
    if set(pages) != {"free", "inactive", "speculative"}:
        raise ValueError("vm_stat required page classes missing")
    return page_size * sum(pages.values())


def parse_swap_used_bytes(output: str) -> int:
    match = _SWAP_USED_PATTERN.search(output)
    if match is None:
        raise ValueError("vm.swapusage used value missing")
    multipliers = {"K": 1024, "M": 1024**2, "G": 1024**3, "T": 1024**4, "P": 1024**5}
    return int(float(match.group(1)) * multipliers[match.group(2).upper()])


def mac_memory_snapshot(
    run_command: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, int]:
    def read(command: list[str]) -> str:
        completed = run_command(command, check=True, capture_output=True, text=True)
        return completed.stdout

    physical = int(read(["sysctl", "-n", "hw.memsize"]).strip())
    available = parse_vm_stat_available_bytes(read(["vm_stat"]))
    swap_used = parse_swap_used_bytes(read(["sysctl", "vm.swapusage"]))
    return {
        "physical_memory_bytes": physical,
        "available_memory_bytes": available,
        "swap_used_bytes": swap_used,
    }


def current_live_host_identity(
    run_command: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    completed = run_command(
        ["sysctl", "-n", "hw.model"], check=True, capture_output=True, text=True
    )
    physical = int(
        run_command(
            ["sysctl", "-n", "hw.memsize"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    )
    return {
        "hostname": platform.node(),
        "hardware_model": completed.stdout.strip(),
        "physical_memory_bytes": physical,
        "python_version": platform.python_version(),
        "torch_version": importlib.metadata.version("torch"),
        "transformers_version": importlib.metadata.version("transformers"),
        "device": "mps",
        "dtype": "float16",
    }


def assert_live_host_matches_calibration(
    current: Mapping[str, Any], calibrated: Mapping[str, Any]
) -> None:
    identity_fields = (
        "hardware_model",
        "physical_memory_bytes",
        "python_version",
        "torch_version",
        "transformers_version",
        "device",
        "dtype",
    )
    if any(current.get(field) != calibrated.get(field) for field in identity_fields):
        raise RuntimeError("live host identity does not match load calibration")


def require_live_authorization(authorize_capacity_jump_one_shot: bool) -> None:
    if authorize_capacity_jump_one_shot is not True:
        raise PermissionError(
            "capacity-jump model execution requires explicit one-shot authorization"
        )


def _model_snapshot_path(cache_root: Path, model_id: str, revision: str) -> Path:
    return cache_root / ("models--" + model_id.replace("/", "--")) / "snapshots" / revision


def _live_model_worker(
    queue: Any,
    *,
    repo_root: str,
    model_spec: dict[str, Any],
    cache_root: str,
    device: str,
    preload_swap_used_bytes: int,
) -> None:
    try:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        root = Path(repo_root)
        model_id = model_spec["model_id"]
        revision = model_spec["revision"]
        tokenizer = AutoTokenizer.from_pretrained(
            model_id, revision=revision, cache_dir=cache_root, local_files_only=True
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            cache_dir=cache_root,
            local_files_only=True,
            torch_dtype=torch.float16,
        )
        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS device is unavailable")
        model.to(device)
        model.eval()

        def assert_runtime_resource_floor() -> None:
            memory = mac_memory_snapshot()
            if memory["available_memory_bytes"] < 8 * GIB:
                raise RuntimeError("runtime available-memory floor breached")
            if memory["swap_used_bytes"] > preload_swap_used_bytes:
                raise RuntimeError("runtime swap delta breached")

        assert_runtime_resource_floor()
        cells: list[dict[str, Any]] = []
        all_pseudovalues: dict[str, dict[str, float]] = {}
        for positive_id, control_id in PROMPT_CONTROL_PAIRS:
            assert_runtime_resource_floor()
            positive, control = _load_prompt_pair(root, positive_id, control_id)
            layer_vectors = {layer: {} for layer in LAYER_INDICES[model_spec["model_key"]]}
            for prompt in positive["prompts"]:
                encoded = tokenizer(prompt["text"], return_tensors="pt")
                encoded = {key: value.to(device) for key, value in encoded.items()}
                with torch.inference_mode():
                    outputs = model(**encoded, output_hidden_states=True)
                token_index = int(encoded["attention_mask"].sum().item()) - 1
                for layer in layer_vectors:
                    vector = (
                        outputs.hidden_states[layer][0, token_index]
                        .detach()
                        .float()
                        .cpu()
                        .numpy()
                    )
                    layer_vectors[layer][prompt["prompt_id"]] = vector.tolist()
                del outputs, encoded
            for layer, prompt_vectors in layer_vectors.items():
                cell, pseudovalues = analyze_family_layer(
                    model_key=model_spec["model_key"],
                    layer_index=layer,
                    positive=positive,
                    control=control,
                    prompt_vectors=prompt_vectors,
                )
                cells.append(cell)
                all_pseudovalues[cell["cell_id"]] = pseudovalues
            del layer_vectors
            gc.collect()
            if device == "mps":
                torch.mps.empty_cache()
            assert_runtime_resource_floor()
        del model, tokenizer
        gc.collect()
        if device == "mps":
            torch.mps.empty_cache()
        queue.put({"valid": True, "cells": cells, "pseudovalues": all_pseudovalues})
    except Exception as exc:  # noqa: BLE001 - child must return sanitized failure
        queue.put({"valid": False, "error_type": type(exc).__name__, "error": str(exc)})


def execute_live_capacity_jump(
    *,
    repo_root: Path,
    output_dir: Path,
    hf_hub_cache: Path,
    load_calibration_package_dir: Path,
    device: str,
    authorize_capacity_jump_one_shot: bool,
    memory_probe: Callable[[], dict[str, int]] = mac_memory_snapshot,
    host_probe: Callable[[], dict[str, Any]] = current_live_host_identity,
    execution_state: dict[str, Any] | None = None,
) -> Path:
    # This check intentionally precedes output, hardware, cache, and model access.
    require_live_authorization(authorize_capacity_jump_one_shot)
    require_real_snapshot_asset_attestation_integration()
    if device != "mps":
        raise ValueError("capacity runner requires the calibrated mps device")
    root = repo_root.resolve()
    resolved_output = output_dir.expanduser().resolve()
    resolved_cache = hf_hub_cache.expanduser().resolve()
    resolved_calibration = load_calibration_package_dir.expanduser().resolve()
    assert_path_outside_repo(resolved_output, root)
    assert_path_outside_repo(resolved_cache, root)
    assert_path_outside_repo(resolved_calibration, root)
    if resolved_output.exists():
        raise FileExistsError("capacity output directory must not already exist")
    state = execution_state if execution_state is not None else {}
    state.update(
        {
            "failure_stage": "contract_and_software_preflight",
            "model_cache_or_weights_accessed": False,
            "hardware_memory_accessed": False,
            "completed_cells": [],
            "model_resource_receipts": {},
            "load_calibration_receipt_sha256": None,
        }
    )
    contract = load_json_object(root / CONTRACT_PATH)
    preregistration = load_json_object(root / PREREGISTRATION_PATH)
    registry = load_json_object(root / MODEL_REGISTRY_PATH)
    preflight = build_runner_preflight(
        repo_root=root,
        contract=contract,
        preregistration=preregistration,
        model_registry=registry,
    )
    if preflight["valid"] is not True:
        raise RuntimeError("capacity runner software preflight failed")
    state["failure_stage"] = "load_calibration_binding"
    calibration_validation = validate_load_calibration_package(
        resolved_calibration, repo_root=root
    )
    if calibration_validation["valid"] is not True:
        raise RuntimeError("capacity runner load calibration package is invalid")
    calibration = load_json_object(resolved_calibration / LOAD_CALIBRATION_FILENAME)
    if calibration.get("synthetic_only") is not False:
        raise RuntimeError("capacity runner requires a non-synthetic load calibration")
    if calibration.get("outcome_status") != "PASS" or calibration.get(
        "all_models_passed"
    ) is not True:
        raise RuntimeError("capacity runner requires a passing load calibration")
    calibration_rows = {
        row["model_key"]: row for row in calibration["model_receipts"]
    }
    calibration_sha256 = canonical_json_sha256(calibration)
    state["load_calibration_receipt_sha256"] = calibration_sha256
    state["failure_stage"] = "live_host_identity_binding"
    state["hardware_memory_accessed"] = True
    current_host = host_probe()
    assert_live_host_matches_calibration(
        current_host, calibration["model_receipts"][0]["host_identity"]
    )
    state["live_host_identity"] = current_host
    registry_models = {model["model_key"]: model for model in registry["models"]}
    state["contract"] = contract
    state["preregistration"] = preregistration
    state["registry"] = registry
    state["failure_stage"] = "initial_memory_preflight"
    initial_memory = memory_probe()
    completed_cells: list[dict[str, Any]] = []
    all_pseudovalues: dict[str, dict[str, float]] = {}
    model_resource_receipts: dict[str, Any] = {}
    for model_key in MODEL_KEYS:
        state["failure_stage"] = f"{model_key}_resource_preflight"
        model_spec = registry_models[model_key]
        snapshot = _model_snapshot_path(
            resolved_cache, model_spec["model_id"], model_spec["revision"]
        )
        state["model_cache_or_weights_accessed"] = True
        weight_receipt = validate_snapshot_against_weight_contract(
            snapshot, model_key=model_key
        )
        calibration_row = calibration_rows[model_key]
        if weight_receipt != calibration_row["weight_receipt"]:
            raise RuntimeError("live model weights do not match load calibration")
        preload_memory = memory_probe()
        calibrated_available = int(
            calibration_row["preload_available_memory_bytes"]
        )
        calibrated_swap = int(calibration_row["preload_swap_used_bytes"])
        minimum_available = math.floor(0.9 * calibrated_available)
        resource_receipt = {
            "weight_receipt": weight_receipt,
            "load_calibration_receipt_sha256": calibration_sha256,
            "calibration_preload_available_memory_bytes": calibrated_available,
            "calibration_preload_swap_used_bytes": calibrated_swap,
            "required_current_available_memory_bytes": minimum_available,
            "observed_available_memory_bytes": int(
                preload_memory["available_memory_bytes"]
            ),
            "observed_swap_used_bytes": int(preload_memory["swap_used_bytes"]),
            "current_available_memory_gate_passed": int(
                preload_memory["available_memory_bytes"]
            )
            >= minimum_available,
            "current_swap_gate_passed": int(preload_memory["swap_used_bytes"])
            <= calibrated_swap,
        }
        resource_receipt["calibration_bound_preload_gate_passed"] = (
            resource_receipt["current_available_memory_gate_passed"]
            and resource_receipt["current_swap_gate_passed"]
        )
        model_resource_receipts[model_key] = dict(resource_receipt)
        state["model_resource_receipts"] = dict(model_resource_receipts)
        if resource_receipt["calibration_bound_preload_gate_passed"] is not True:
            raise RuntimeError("capacity runner calibration-bound preload gate failed")
        context = multiprocessing.get_context("spawn")
        result_queue = context.Queue()
        process = context.Process(
            target=_live_model_worker,
            kwargs={
                "queue": result_queue,
                "repo_root": str(root),
                "model_spec": model_spec,
                "cache_root": str(resolved_cache),
                "device": device,
                "preload_swap_used_bytes": preload_memory["swap_used_bytes"],
            },
        )
        state["failure_stage"] = f"{model_key}_child_execution"
        process.start()
        while True:
            try:
                result = result_queue.get(timeout=5)
                break
            except queue_module.Empty:
                if not process.is_alive():
                    process.join()
                    raise RuntimeError(
                        f"capacity model child exited with code {process.exitcode} without a receipt"
                    )
        process.join(timeout=30)
        if process.is_alive():
            process.terminate()
            process.join(timeout=30)
            raise RuntimeError("capacity model child did not exit after returning a receipt")
        if process.exitcode != 0:
            raise RuntimeError(f"capacity model child exited with code {process.exitcode}")
        if result.get("valid") is not True:
            raise RuntimeError(
                f"capacity model child failed:{result.get('error_type')}:{result.get('error')}"
            )
        completed_cells.extend(result["cells"])
        all_pseudovalues.update(result["pseudovalues"])
        state["completed_cells"] = list(completed_cells)
        state["failure_stage"] = f"{model_key}_post_child_recovery"
        post_memory = memory_probe()
        if post_memory["swap_used_bytes"] > preload_memory["swap_used_bytes"]:
            raise RuntimeError("post-child swap delta breached")
        if post_memory["available_memory_bytes"] < int(
            0.9 * preload_memory["available_memory_bytes"]
        ):
            raise RuntimeError("post-child available-memory recovery gate failed")
        model_resource_receipts[model_key] = {
            **resource_receipt,
            "post_child_available_memory_bytes": post_memory["available_memory_bytes"],
            "post_child_swap_used_bytes": post_memory["swap_used_bytes"],
            "child_exitcode": process.exitcode,
        }
        state["model_resource_receipts"] = dict(model_resource_receipts)
    state["failure_stage"] = "joint_max_stat_and_capacity_summary"
    adjusted = max_stat_adjusted_pvalues(all_pseudovalues)
    gated_cells = apply_cell_gates(completed_cells, adjusted)
    model_aggregates, comparison = summarize_models_and_capacity(gated_cells)
    plan = {
        "schema_version": "sno.neural_geometry.capacity_jump_live_plan.v1",
        "runner_implementation_id": RUNNER_IMPLEMENTATION_ID,
        "analysis_runner_contract_id": CONTRACT_ID,
        "analysis_runner_contract_sha256": CONTRACT_CANONICAL_SHA256,
        "cell_universe_amendment_id": CELL_UNIVERSE_AMENDMENT_ID,
        "cell_universe_amendment_sha256": CELL_UNIVERSE_AMENDMENT_SHA256,
        "asset_binding_contract_id": ASSET_BINDING_CONTRACT_ID,
        "asset_binding_contract_sha256": ASSET_BINDING_CONTRACT_SHA256,
        "resource_amendment_id": AMENDMENT_ID,
        "resource_amendment_sha256": AMENDMENT_CANONICAL_SHA256,
        "load_calibration_receipt_sha256": calibration_sha256,
        "model_order": list(MODEL_KEYS),
        "device": device,
        "required_authorization_flag": AUTHORIZATION_FLAG,
        "one_shot_authorization_received": True,
        "input_bindings": {
            "analysis_runner_contract_sha256": CONTRACT_CANONICAL_SHA256,
            "cell_universe_amendment_sha256": CELL_UNIVERSE_AMENDMENT_SHA256,
            "asset_binding_contract_sha256": ASSET_BINDING_CONTRACT_SHA256,
            "resource_amendment_sha256": AMENDMENT_CANONICAL_SHA256,
            "load_calibration_receipt_sha256": calibration_sha256,
            "preregistration_canonical_sha256": canonical_json_sha256(preregistration),
            "model_registry_canonical_sha256": canonical_json_sha256(registry),
            "prompt_fixture_bindings_canonical_sha256": canonical_json_sha256(
                contract["prompt_fixture_bindings"]
            ),
        },
        "model_resource_receipts": model_resource_receipts,
    }
    summary = {
        "schema_version": LIVE_SUMMARY_SCHEMA_VERSION,
        "evidence_class": "EXPLORATORY_CAPACITY_JUMP_MODEL_EXECUTION",
        "claim_classification": "capacity_jump_result_not_mechanistic_causal_or_scientific_claim",
        "runner_implementation_id": RUNNER_IMPLEMENTATION_ID,
        "analysis_runner_contract_id": CONTRACT_ID,
        "analysis_runner_contract_sha256": CONTRACT_CANONICAL_SHA256,
        "cell_universe_amendment_id": CELL_UNIVERSE_AMENDMENT_ID,
        "cell_universe_amendment_sha256": CELL_UNIVERSE_AMENDMENT_SHA256,
        "asset_binding_contract_id": ASSET_BINDING_CONTRACT_ID,
        "asset_binding_contract_sha256": ASSET_BINDING_CONTRACT_SHA256,
        "resource_amendment_id": AMENDMENT_ID,
        "resource_amendment_sha256": AMENDMENT_CANONICAL_SHA256,
        "load_calibration_receipt_sha256": calibration_sha256,
        "load_calibration_all_models_passed": True,
        "live_host_identity": current_host,
        "comparison": comparison,
        "outcome_status": "COMPLETED",
        "model_aggregate_files": dict(MODEL_FILENAMES),
        "resample_count": RESAMPLE_COUNT,
        "resample_seed": RESAMPLE_SEED,
        "initial_memory": initial_memory,
        "one_shot_authorization_received": True,
        "automatic_retry_authorized": False,
        "raw_activations_persisted": False,
        "raw_logits_persisted": False,
        "jackknife_pseudovalues_persisted": False,
        "stage2g_support_read": False,
        "scientific_claim_ready": False,
    }
    package_id = "capacity_jump_live_" + canonical_json_sha256(
        {"summary": summary, "models": model_aggregates}
    )[:20]
    staging = Path(
        tempfile.mkdtemp(prefix=f".{resolved_output.name}.staging-", dir=resolved_output.parent)
    )
    try:
        state["failure_stage"] = "exact_package_publish"
        write_json_object(staging / PLAN_FILENAME, plan)
        for model_key, filename in MODEL_FILENAMES.items():
            write_json_object(staging / filename, model_aggregates[model_key])
        write_json_object(staging / SUMMARY_FILENAME, summary)
        write_json_object(
            staging / MANIFEST_FILENAME,
            _manifest_for_directory(staging, synthetic_only=False, package_id=package_id),
        )
        validation = _validate_live_package(staging, repo_root=root)
        if validation["valid"] is not True:
            raise ValueError("capacity live package failed producer validation")
        os.replace(staging, resolved_output)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return resolved_output


def _failure_model_aggregate(
    model_key: str, completed_cells: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    cells = sorted(
        [cell for cell in completed_cells if cell.get("model_key") == model_key],
        key=lambda item: item["cell_id"],
    )
    return {
        "schema_version": "sno.neural_geometry_capacity_jump_failure_model_aggregate.v1",
        "model_key": model_key,
        "evidence_class": "EXPLORATORY_CAPACITY_JUMP_OPERATIONAL_FAILURE",
        "claim_classification": "partial_aggregate_not_scientific_evidence",
        "completion_status": (
            "MODEL_AGGREGATION_COMPLETE_JOINT_INFERENCE_NOT_COMPLETED"
            if len(cells) == 10
            else "MODEL_NOT_COMPLETED"
        ),
        "completed_cell_count": len(cells),
        "cells": cells,
        "pocket_gate_evaluated": False,
        "raw_activations_persisted": False,
        "raw_logits_persisted": False,
        "jackknife_pseudovalues_persisted": False,
        "scientific_claim_ready": False,
    }


def _validate_live_package(package_dir: Path, *, repo_root: Path) -> dict[str, Any]:
    errors: list[str] = []
    declared = package_dir.expanduser()
    directory = declared.resolve()
    try:
        assert_path_outside_repo(directory, repo_root.resolve())
    except RuntimeError:
        errors.append("package_must_be_outside_repo")
    if declared.is_symlink() or not directory.is_dir():
        errors.append("package_missing_or_symlinked")
    elif any(path.is_symlink() for path in directory.rglob("*")):
        errors.append("package_contains_symlink")
    observed_files = (
        {path.name for path in directory.iterdir() if path.is_file()}
        if directory.is_dir()
        else set()
    )
    if observed_files != EXPECTED_PACKAGE_FILES:
        errors.append("package_file_set_mismatch")
    payloads: dict[str, dict[str, Any]] = {}
    if not errors:
        for filename in sorted(EXPECTED_PACKAGE_FILES):
            try:
                payloads[filename] = load_json_object(directory / filename)
            except (OSError, ValueError, json.JSONDecodeError) as exc:
                errors.append(f"package_load_error:{filename}:{type(exc).__name__}")
    manifest = payloads.get(MANIFEST_FILENAME, {})
    if manifest:
        if manifest.get("cell_universe_amendment_id") != CELL_UNIVERSE_AMENDMENT_ID:
            errors.append("manifest_cell_universe_amendment_id_mismatch")
        if manifest.get("cell_universe_amendment_sha256") != CELL_UNIVERSE_AMENDMENT_SHA256:
            errors.append("manifest_cell_universe_amendment_sha256_mismatch")
        if manifest.get("asset_binding_contract_id") != ASSET_BINDING_CONTRACT_ID:
            errors.append("manifest_asset_binding_contract_id_mismatch")
        if manifest.get("asset_binding_contract_sha256") != ASSET_BINDING_CONTRACT_SHA256:
            errors.append("manifest_asset_binding_contract_sha256_mismatch")
        if manifest.get("exact_file_set") != sorted(EXPECTED_PACKAGE_FILES):
            errors.append("manifest_file_set_mismatch")
        observed_entries = {
            row.get("path"): row for row in manifest.get("files", []) if isinstance(row, dict)
        }
        for filename in EXPECTED_PACKAGE_FILES - {MANIFEST_FILENAME}:
            row = observed_entries.get(filename)
            path = directory / filename
            if not isinstance(row, dict) or row.get("sha256") != _sha256_file(path):
                errors.append(f"manifest_sha256_mismatch:{filename}")
            elif row.get("size_bytes") != path.stat().st_size:
                errors.append(f"manifest_size_mismatch:{filename}")
    aggregate_payload = {
        key: payloads.get(filename, {}) for key, filename in MODEL_FILENAMES.items()
    }
    if PROHIBITED_AGGREGATE_FIELDS.intersection(_iter_field_names(aggregate_payload)):
        errors.append("package_contains_prohibited_aggregate_fields")
    summary = payloads.get(SUMMARY_FILENAME, {})
    if summary:
        if summary.get("scientific_claim_ready") is not False:
            errors.append("summary_scientific_claim_boundary_mismatch")
        if summary.get("cell_universe_amendment_id") != CELL_UNIVERSE_AMENDMENT_ID:
            errors.append("summary_cell_universe_amendment_id_mismatch")
        if summary.get("cell_universe_amendment_sha256") != CELL_UNIVERSE_AMENDMENT_SHA256:
            errors.append("summary_cell_universe_amendment_sha256_mismatch")
        if summary.get("asset_binding_contract_id") != ASSET_BINDING_CONTRACT_ID:
            errors.append("summary_asset_binding_contract_id_mismatch")
        if summary.get("asset_binding_contract_sha256") != ASSET_BINDING_CONTRACT_SHA256:
            errors.append("summary_asset_binding_contract_sha256_mismatch")
    plan = payloads.get(PLAN_FILENAME, {})
    if plan:
        if plan.get("cell_universe_amendment_id") != CELL_UNIVERSE_AMENDMENT_ID:
            errors.append("plan_cell_universe_amendment_id_mismatch")
        if plan.get("cell_universe_amendment_sha256") != CELL_UNIVERSE_AMENDMENT_SHA256:
            errors.append("plan_cell_universe_amendment_sha256_mismatch")
        if plan.get("asset_binding_contract_id") != ASSET_BINDING_CONTRACT_ID:
            errors.append("plan_asset_binding_contract_id_mismatch")
        if plan.get("asset_binding_contract_sha256") != ASSET_BINDING_CONTRACT_SHA256:
            errors.append("plan_asset_binding_contract_sha256_mismatch")
    return {
        "schema_version": "sno.neural_geometry_capacity_jump_live_package_validation.v1",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "package_dir": str(directory),
        "scientific_claim_ready": False,
    }


def _publish_live_failure_package(
    *, repo_root: Path, output_dir: Path, state: Mapping[str, Any], error: Exception
) -> Path:
    completed_cells = list(state.get("completed_cells", []))
    contract = state.get("contract", {})
    preregistration = state.get("preregistration", {})
    registry = state.get("registry", {})
    input_bindings = {
        "analysis_runner_contract_sha256": CONTRACT_CANONICAL_SHA256,
        "cell_universe_amendment_sha256": CELL_UNIVERSE_AMENDMENT_SHA256,
        "asset_binding_contract_sha256": ASSET_BINDING_CONTRACT_SHA256,
        "resource_amendment_sha256": AMENDMENT_CANONICAL_SHA256,
        "load_calibration_receipt_sha256": state.get(
            "load_calibration_receipt_sha256"
        ),
        "preregistration_canonical_sha256": (
            canonical_json_sha256(preregistration) if preregistration else None
        ),
        "model_registry_canonical_sha256": (
            canonical_json_sha256(registry) if registry else None
        ),
        "prompt_fixture_bindings_canonical_sha256": (
            canonical_json_sha256(contract["prompt_fixture_bindings"])
            if contract.get("prompt_fixture_bindings")
            else None
        ),
    }
    plan = {
        "schema_version": "sno.neural_geometry.capacity_jump_live_plan.v1",
        "runner_implementation_id": RUNNER_IMPLEMENTATION_ID,
        "cell_universe_amendment_id": CELL_UNIVERSE_AMENDMENT_ID,
        "cell_universe_amendment_sha256": CELL_UNIVERSE_AMENDMENT_SHA256,
        "asset_binding_contract_id": ASSET_BINDING_CONTRACT_ID,
        "asset_binding_contract_sha256": ASSET_BINDING_CONTRACT_SHA256,
        "resource_amendment_id": AMENDMENT_ID,
        "resource_amendment_sha256": AMENDMENT_CANONICAL_SHA256,
        "required_authorization_flag": AUTHORIZATION_FLAG,
        "one_shot_authorization_received": True,
        "input_bindings": input_bindings,
        "model_order": list(MODEL_KEYS),
        "model_resource_receipts": dict(state.get("model_resource_receipts", {})),
    }
    models = {
        key: _failure_model_aggregate(key, completed_cells) for key in MODEL_KEYS
    }
    summary = {
        "schema_version": LIVE_SUMMARY_SCHEMA_VERSION,
        "evidence_class": "EXPLORATORY_CAPACITY_JUMP_OPERATIONAL_FAILURE",
        "claim_classification": "operational_failure_not_scientific_evidence",
        "runner_implementation_id": RUNNER_IMPLEMENTATION_ID,
        "cell_universe_amendment_id": CELL_UNIVERSE_AMENDMENT_ID,
        "cell_universe_amendment_sha256": CELL_UNIVERSE_AMENDMENT_SHA256,
        "asset_binding_contract_id": ASSET_BINDING_CONTRACT_ID,
        "asset_binding_contract_sha256": ASSET_BINDING_CONTRACT_SHA256,
        "resource_amendment_id": AMENDMENT_ID,
        "resource_amendment_sha256": AMENDMENT_CANONICAL_SHA256,
        "load_calibration_receipt_sha256": state.get(
            "load_calibration_receipt_sha256"
        ),
        "live_host_identity": state.get("live_host_identity"),
        "input_bindings": input_bindings,
        "outcome_status": "FAIL_OPERATIONAL",
        "failure_code": type(error).__name__,
        "failure_stage": state.get("failure_stage", "unclassified_execution"),
        "completed_model_keys": [
            key for key in MODEL_KEYS if models[key]["completed_cell_count"] == 10
        ],
        "completed_cell_count": len(completed_cells),
        "model_aggregate_files": dict(MODEL_FILENAMES),
        "one_shot_authorization_received": True,
        "automatic_retry_authorized": False,
        "next_step": "stop_preserve_receipt_and_require_new_explicit_decision",
        "raw_activations_persisted": False,
        "raw_logits_persisted": False,
        "jackknife_pseudovalues_persisted": False,
        "stage2g_support_read": False,
        "stage2g_role_reopened": False,
        "scientific_claim_ready": False,
    }
    package_id = "capacity_jump_failure_" + canonical_json_sha256(
        {"plan": plan, "models": models, "summary": summary}
    )[:20]
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.staging-", dir=output_dir.parent)
    )
    try:
        write_json_object(staging / PLAN_FILENAME, plan)
        for model_key, filename in MODEL_FILENAMES.items():
            write_json_object(staging / filename, models[model_key])
        write_json_object(staging / SUMMARY_FILENAME, summary)
        write_json_object(
            staging / MANIFEST_FILENAME,
            _manifest_for_directory(
                staging,
                synthetic_only=False,
                package_id=package_id,
                model_cache_or_weights_accessed=bool(
                    state.get("model_cache_or_weights_accessed", False)
                ),
                hardware_memory_accessed=bool(
                    state.get("hardware_memory_accessed", False)
                ),
            ),
        )
        validation = _validate_live_package(staging, repo_root=repo_root)
        if validation["valid"] is not True:
            raise ValueError("capacity failure package failed producer validation")
        os.replace(staging, output_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return output_dir


def write_live_capacity_jump_package(
    *,
    repo_root: Path,
    output_dir: Path,
    hf_hub_cache: Path,
    load_calibration_package_dir: Path,
    device: str,
    authorize_capacity_jump_one_shot: bool,
    memory_probe: Callable[[], dict[str, int]] = mac_memory_snapshot,
    host_probe: Callable[[], dict[str, Any]] = current_live_host_identity,
) -> Path:
    # This wrapper owns one-shot failure preservation; authorization remains first.
    require_live_authorization(authorize_capacity_jump_one_shot)
    require_real_snapshot_asset_attestation_integration()
    root = repo_root.resolve()
    resolved_output = output_dir.expanduser().resolve()
    assert_path_outside_repo(resolved_output, root)
    if resolved_output.exists():
        raise FileExistsError("capacity output directory must not already exist")
    state: dict[str, Any] = {}
    try:
        return execute_live_capacity_jump(
            repo_root=root,
            output_dir=resolved_output,
            hf_hub_cache=hf_hub_cache,
            load_calibration_package_dir=load_calibration_package_dir,
            device=device,
            authorize_capacity_jump_one_shot=True,
            memory_probe=memory_probe,
            host_probe=host_probe,
            execution_state=state,
        )
    except Exception as exc:  # noqa: BLE001 - preserve the consumed one-shot failure
        return _publish_live_failure_package(
            repo_root=root,
            output_dir=resolved_output,
            state=state,
            error=exc,
        )


def _load_preflight_inputs(repo_root: Path) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    return (
        load_json_object(repo_root / CONTRACT_PATH),
        load_json_object(repo_root / PREREGISTRATION_PATH),
        load_json_object(repo_root / MODEL_REGISTRY_PATH),
    )


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate the capacity-jump runner with synthetic-only conformance."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--package-dir", type=Path)
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    try:
        if args.package_dir is not None:
            report = validate_synthetic_conformance_package(
                package_dir=args.package_dir, repo_root=root
            )
        else:
            contract, preregistration, registry = _load_preflight_inputs(root)
            report = build_runner_preflight(
                repo_root=root,
                contract=contract,
                preregistration=preregistration,
                model_registry=registry,
            )
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as exc:
        report = {
            "schema_version": PREFLIGHT_SCHEMA_VERSION,
            "valid": False,
            "errors": [f"capacity_runner_preflight_error:{type(exc).__name__}:{exc}"],
            "model_cache_read": False,
            "hardware_memory_read": False,
            "model_loaded": False,
            "model_inference_used": False,
            "capacity_one_shot_authorized": False,
            "stage2g_role_reopened": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(report)


def synthetic_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Build a deterministic synthetic-only capacity-jump runner package."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    try:
        package = write_synthetic_conformance_package(
            repo_root=root, output_dir=args.output_dir
        )
        report = validate_synthetic_conformance_package(
            package_dir=package, repo_root=root
        )
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as exc:
        report = {
            "schema_version": SYNTHETIC_VALIDATION_SCHEMA_VERSION,
            "valid": False,
            "errors": [f"capacity_synthetic_package_error:{type(exc).__name__}:{exc}"],
            "synthetic_only": True,
            "model_cache_or_weights_accessed": False,
            "hardware_memory_accessed": False,
            "model_loaded": False,
            "model_inference_used": False,
            "capacity_one_shot_authorized": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(report)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Execute the separately authorized 410M-versus-12B capacity jump."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hf-hub-cache", type=Path, required=True)
    parser.add_argument("--load-calibration-package-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("mps",), default="mps")
    parser.add_argument(AUTHORIZATION_FLAG, action="store_true")
    args = parser.parse_args(argv)
    try:
        package = write_live_capacity_jump_package(
            repo_root=args.repo_root,
            output_dir=args.output_dir,
            hf_hub_cache=args.hf_hub_cache,
            load_calibration_package_dir=args.load_calibration_package_dir,
            device=args.device,
            authorize_capacity_jump_one_shot=args.authorize_capacity_jump_one_shot,
        )
        summary = load_json_object(package / SUMMARY_FILENAME)
        completed = summary.get("outcome_status") != "FAIL_OPERATIONAL"
        report = {
            "schema_version": "sno.neural_geometry.capacity_jump_execution_receipt.v1",
            "valid": completed,
            "package_dir": str(package),
            "one_shot_execution_consumed": True,
            "outcome_status": summary.get("outcome_status", "COMPLETED"),
            "automatic_retry_authorized": False,
            "scientific_claim_ready": False,
        }
    except (OSError, PermissionError, RuntimeError, TypeError, ValueError) as exc:
        report = {
            "schema_version": "sno.neural_geometry.capacity_jump_execution_receipt.v1",
            "valid": False,
            "errors": [f"capacity_jump_execution_error:{type(exc).__name__}:{exc}"],
            "one_shot_execution_consumed": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(report)


if __name__ == "__main__":
    main()
