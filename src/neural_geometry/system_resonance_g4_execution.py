"""Execute the frozen, one-shot Pythia 410M G4 affine-ridge trial.

The module is intentionally narrow.  It opens shortcut-training, calibration,
and the six frozen primary groups exactly once.  Replication groups are listed
in the pre-model-load split lock but are never loaded or generated.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
import os
import platform
import shutil
import subprocess
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from neural_geometry.prompt_sets import load_prompt_set
from neural_geometry.smoke_gpt2 import (
    assert_path_outside_repo,
    model_cache_snapshot_path,
    select_final_non_padding_token,
)
from neural_geometry.system_resonance_g3r import (
    _cost_entries,
    _model_parameter_count,
    _peak_rss,
    canonical_json_sha256,
    direct_replay_layer12_to24,
    load_json,
    ordered_target_metric_vector,
    sha256_file,
    utc_now,
    write_json,
    write_json_atomic_new,
    write_jsonl,
)
from neural_geometry.system_resonance_g4_conformance import (
    PENALTY_GRID,
    _errors,
    _fit_normalizer,
    _fit_select_evaluate,
    _normalize,
)


PROTOCOL_SCHEMA_VERSION = "neural-shortcut-trial-execution.v0.3"
PACKAGE_SCHEMA_VERSION = "sno.system_resonance_g4_execution_package.v0.1"
MANIFEST_SCHEMA_VERSION = "sno.system_resonance_g4_execution_manifest.v0.1"
RECORD_SCHEMA_VERSION = "sno.system_resonance_g4_group_record.v0.1"
RESULT_SCHEMA_VERSION = "sno.system_resonance_g4_primary_result.v0.1"
COST_SCHEMA_VERSION = "sno.system_resonance_g4_cost_ledger.v0.1"
CHECKS_SCHEMA_VERSION = "sno.system_resonance_g4_execution_checks.v0.1"
TELEMETRY_SCHEMA_VERSION = "sno.system_resonance_g4_execution_telemetry.v0.1"

EXPECTED_ROLE_COUNTS = {
    "shortcut_training": 15,
    "shortcut_calibration": 9,
    "primary_evaluation": 6,
    "replication": 4,
}
GENERATED_ROLE_COUNTS = {
    "shortcut_training": 15,
    "shortcut_calibration": 9,
    "primary_evaluation": 6,
}
SPLIT_RANGES = (
    ("shortcut_training", 0, 60),
    ("shortcut_calibration", 60, 75),
    ("primary_evaluation", 75, 90),
    ("replication", 90, 100),
)
PACKAGE_PATHS = {
    "assignment_lock": "split/assignment_lock.json",
    "records": "records/group_records.jsonl",
    "primary_result": "results/primary_result.json",
    "cost_ledger": "cost/cost_ledger.json",
    "checks": "conformance/checks.json",
    "provenance": "provenance/provenance.json",
    "telemetry": "operations/telemetry.json",
}
REQUIRED_CHECK_IDS = [
    "execution-binding-preflight",
    "pre-model-load-split-lock",
    "frozen-roster-and-role-counts",
    "replication-remained-unopened",
    "finite-four-vector-records",
    "direct-replay-fidelity",
    "training-only-normalization",
    "calibration-only-selection-and-no-refit",
    "all-controls-reported",
    "dual-profile-cost-reporting",
    "continuous-complete-primary-reporting",
    "exact-complete-package",
    "telemetry-and-claim-boundary",
]


def _git(repo_root: Path, *args: str) -> str:
    completed = subprocess.run(
        ["git", *args],
        cwd=repo_root,
        check=True,
        capture_output=True,
        text=True,
    )
    return completed.stdout.strip()


def _require_sha256(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 64
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest")
    return value


def _require_commit(value: Any, label: str) -> str:
    if (
        not isinstance(value, str)
        or len(value) != 40
        or any(character not in "0123456789abcdef" for character in value)
    ):
        raise ValueError(f"{label} must be a full lowercase Git commit")
    return value


def _phase_seconds(started: float) -> float:
    return max(time.perf_counter() - started, 1e-9)


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        value = json.loads(line)
        if not isinstance(value, dict):
            raise ValueError(f"expected JSON object row at {path}")
        rows.append(value)
    return rows


def _assignment(group_id: str, prompt_set_id: str, split_salt: str) -> dict[str, Any]:
    digest = __import__("hashlib").sha256(
        f"{split_salt}:{group_id}".encode("utf-8")
    ).hexdigest()
    bucket = int(digest, 16) % 100
    role = next(
        role
        for role, lower, upper in SPLIT_RANGES
        if lower <= bucket < upper
    )
    return {
        "group_id": group_id,
        "prompt_set_id": prompt_set_id,
        "assignment_sha256": digest,
        "bucket": bucket,
        "role": role,
    }


def build_roster_and_assignments(
    repo_root: Path, protocol: Mapping[str, Any]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    design = protocol["frozen_design"]
    excluded = set(design["excluded_prompt_set_ids"])
    roster: list[dict[str, Any]] = []
    seen_excluded: set[str] = set()
    for path in sorted((repo_root / "protocols" / "prompt_sets").glob("*.json")):
        value = load_json(path)
        prompt_set_id = value.get("prompt_set_id")
        if not isinstance(prompt_set_id, str) or not prompt_set_id:
            raise ValueError(f"invalid prompt_set_id in {path}")
        if prompt_set_id in excluded:
            seen_excluded.add(prompt_set_id)
            continue
        prompts = value.get("prompts")
        if not isinstance(prompts, list) or not prompts:
            raise ValueError(f"invalid prompt roster in {path}")
        roster.append(
            {
                "path": path.relative_to(repo_root).as_posix(),
                "prompt_set_id": prompt_set_id,
                "sha256": sha256_file(path),
                "evidence_class": value.get("evidence_class"),
                "control_of": value.get("control_of"),
                "prompt_count": len(prompts),
            }
        )
    roster.sort(key=lambda row: (row["prompt_set_id"], row["path"]))
    if seen_excluded != excluded:
        raise ValueError("the two permanently consumed G3R prompt sets were not found")
    assignments = [
        _assignment(
            f"g4_prospective__{row['prompt_set_id']}",
            row["prompt_set_id"],
            design["split_salt"],
        )
        for row in roster
    ]
    assignments.sort(key=lambda row: (row["prompt_set_id"], row["group_id"]))
    if len(roster) != 34 or dict(
        Counter(row["role"] for row in assignments)
    ) != EXPECTED_ROLE_COUNTS:
        raise ValueError("frozen roster count or split role counts drifted")
    if canonical_json_sha256(roster) != design["roster_sha256"]:
        raise ValueError("frozen prompt-set roster hash drifted")
    if canonical_json_sha256(assignments) != design["assignment_sha256"]:
        raise ValueError("frozen split assignment hash drifted")
    return roster, assignments


def validate_execution_binding(
    *,
    protocol: Mapping[str, Any],
    protocol_path: Path,
    preflight: Mapping[str, Any],
    preflight_path: Path,
    repo_root: Path,
    consumer_repo_root: Path,
    attestation_package: Path,
) -> dict[str, Any]:
    if (
        protocol.get("schema_version") != PROTOCOL_SCHEMA_VERSION
        or protocol.get("protocol_id")
        != "pythia410m-g4-affine-ridge-shortcut-trial.v0.3"
        or protocol.get("contract_status")
        != "one_shot_primary_execution_authorized"
        or protocol.get("evidence_stage") != "E1"
        or protocol.get("evidence_stage_ceiling") != "E2"
    ):
        raise ValueError("unsupported G4 execution protocol identity")
    authorization = protocol.get("authorization")
    if not isinstance(authorization, Mapping):
        raise ValueError("authorization must be an object")
    required_true = (
        "execution_authorized",
        "model_load_authorized",
        "data_generation_authorized",
        "shortcut_training_authorized",
        "primary_evaluation_authorized",
        "explicit_one_shot_primary_authorization",
        "authorization_consumed_on_model_load_attempt",
    )
    if any(authorization.get(flag) is not True for flag in required_true):
        raise ValueError("the one-shot execution authorization is incomplete")
    if (
        authorization.get("replication_authorized") is not False
        or authorization.get("retry_under_same_protocol_authorized") is not False
    ):
        raise ValueError("replication or retry was improperly authorized")
    protocol_sha256 = sha256_file(protocol_path)
    run_id = authorization.get("one_shot_run_id")
    if not isinstance(run_id, str) or not run_id.startswith("pythia410m-g4-primary-"):
        raise ValueError("one-shot run ID is invalid")
    if (
        preflight.get("schema_version")
        != "system-resonance-neural-g4-execution-preflight.v0.1"
        or preflight.get("valid") is not True
        or preflight.get("protocol_sha256") != protocol_sha256
        or preflight.get("one_shot_run_id") != run_id
        or preflight.get("execution_authorized") is not True
        or preflight.get("replication_authorized") is not False
    ):
        raise ValueError("Systems Resonance execution preflight is invalid")
    receipt_without_hash = dict(preflight)
    claimed_receipt_hash = receipt_without_hash.pop("receipt_sha256", None)
    if canonical_json_sha256(receipt_without_hash) != claimed_receipt_hash:
        raise ValueError("execution preflight receipt hash is not self-consistent")

    sources = protocol.get("source_bindings")
    if not isinstance(sources, Mapping):
        raise ValueError("source_bindings must be an object")
    producer = sources.get("producer")
    consumer = sources.get("consumer")
    if not isinstance(producer, Mapping) or not isinstance(consumer, Mapping):
        raise ValueError("producer and consumer source bindings are required")
    producer_commit = _require_commit(producer.get("merged_commit"), "producer commit")
    _require_commit(consumer.get("merged_commit"), "consumer commit")
    if _git(repo_root, "rev-parse", "HEAD") != producer_commit:
        raise ValueError("producer HEAD is not the frozen merged commit")
    if _git(repo_root, "status", "--porcelain"):
        raise ValueError("producer worktree must be clean before the one-shot run")
    implementation_path = repo_root / producer["implementation_path"]
    if sha256_file(implementation_path) != _require_sha256(
        producer.get("implementation_sha256"), "producer implementation hash"
    ):
        raise ValueError("producer implementation hash drifted")
    if _git(consumer_repo_root, "status", "--porcelain"):
        raise ValueError("consumer worktree must be clean before the one-shot run")

    model_binding = protocol.get("model_snapshot_binding")
    if not isinstance(model_binding, Mapping):
        raise ValueError("model_snapshot_binding must be an object")
    manifest_path = attestation_package / "package_manifest.json"
    if sha256_file(manifest_path) != model_binding.get("manifest_sha256"):
        raise ValueError("attestation package manifest hash drifted")
    attestation_manifest = load_json(manifest_path)
    if (
        attestation_manifest.get("package_id") != model_binding.get("package_id")
        or attestation_manifest.get("complete") is not True
        or attestation_manifest.get("g4_execution_authorized") is not False
    ):
        raise ValueError("attestation package identity or boundary drifted")
    return {
        "valid": True,
        "protocol_sha256": protocol_sha256,
        "preflight_sha256": sha256_file(preflight_path),
        "one_shot_run_id": run_id,
        "producer_commit": producer_commit,
    }


def _matrix(
    records: Sequence[Mapping[str, Any]], role: str, field: str, count: int
) -> np.ndarray:
    rows = [row for row in records if row.get("role") == role]
    if len(rows) != count:
        raise ValueError(f"wrong {role} row count: {len(rows)}")
    values = np.asarray([row.get(field) for row in rows], dtype=np.float64)
    if values.shape != (count, 4) or not np.isfinite(values).all():
        raise ValueError(f"{role} {field} must be a finite {count}x4 matrix")
    return values


def analyze_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    train_x = _matrix(records, "shortcut_training", "input_vector", 15)
    train_y = _matrix(records, "shortcut_training", "target_vector", 15)
    calibration_x = _matrix(records, "shortcut_calibration", "input_vector", 9)
    calibration_y = _matrix(records, "shortcut_calibration", "target_vector", 9)
    primary_x = _matrix(records, "primary_evaluation", "input_vector", 6)
    primary_y = _matrix(records, "primary_evaluation", "target_vector", 6)
    flat_train = _matrix(records, "shortcut_training", "flat_feature_vector", 15)
    flat_calibration = _matrix(
        records, "shortcut_calibration", "flat_feature_vector", 9
    )
    flat_primary = _matrix(records, "primary_evaluation", "flat_feature_vector", 6)

    input_location, input_scale = _fit_normalizer(train_x)
    target_location, target_scale = _fit_normalizer(train_y)
    normalized_train_x = _normalize(train_x, input_location, input_scale)
    normalized_calibration_x = _normalize(
        calibration_x, input_location, input_scale
    )
    normalized_primary_x = _normalize(primary_x, input_location, input_scale)
    normalized_train_y = _normalize(train_y, target_location, target_scale)
    normalized_calibration_y = _normalize(
        calibration_y, target_location, target_scale
    )
    normalized_primary_y = _normalize(primary_y, target_location, target_scale)

    candidate = _fit_select_evaluate(
        normalized_train_x,
        normalized_train_y,
        normalized_calibration_x,
        normalized_calibration_y,
        normalized_primary_x,
        normalized_primary_y,
    )
    training_mean = _errors(
        np.repeat(np.mean(normalized_train_y, axis=0, keepdims=True), 6, axis=0),
        normalized_primary_y,
    )
    persistence = _errors(normalized_primary_x, normalized_primary_y)
    rng = np.random.default_rng(73021)
    train_permutation = rng.permutation(15)
    calibration_permutation = rng.permutation(9)
    target_permutation = _fit_select_evaluate(
        normalized_train_x,
        normalized_train_y[train_permutation],
        normalized_calibration_x,
        normalized_calibration_y[calibration_permutation],
        normalized_primary_x,
        normalized_primary_y,
    )
    flat_location, flat_scale = _fit_normalizer(flat_train)
    flat_ablation = _fit_select_evaluate(
        _normalize(flat_train, flat_location, flat_scale),
        normalized_train_y,
        _normalize(flat_calibration, flat_location, flat_scale),
        normalized_calibration_y,
        _normalize(flat_primary, flat_location, flat_scale),
        normalized_primary_y,
    )

    replay_max = max(
        float(row["direct_replay_vector_max_absolute_error"]) for row in records
    )
    candidate_error = float(candidate["evaluation"]["macro_error"])
    within = sum(
        float(error) <= 0.5 for error in candidate["evaluation"]["group_rmse"]
    )
    predictive_gate = bool(
        replay_max <= 0.0001
        and candidate_error <= 0.5
        and within >= 5
        and candidate_error < float(training_mean["macro_error"])
        and candidate_error
        < float(target_permutation["evaluation"]["macro_error"])
    )
    return {
        "schema_version": RESULT_SCHEMA_VERSION,
        "normalization": {
            "quartile_method": "numpy.quantile_method_linear",
            "scale_floor": 0.000001,
            "input_location": input_location.tolist(),
            "input_scale": input_scale.tolist(),
            "target_location": target_location.tolist(),
            "target_scale": target_scale.tolist(),
            "flat_feature_location": flat_location.tolist(),
            "flat_feature_scale": flat_scale.tolist(),
            "fit_role": "shortcut_training",
        },
        "candidate": candidate,
        "controls": {
            "training_mean": training_mean,
            "layer12_persistence": persistence,
            "target_permutation": {
                **target_permutation,
                "seed": 73021,
                "training_permutation_sha256": canonical_json_sha256(
                    train_permutation.tolist()
                ),
                "calibration_permutation_sha256": canonical_json_sha256(
                    calibration_permutation.tolist()
                ),
            },
            "flat_feature_ablation": flat_ablation,
        },
        "direct_replay": {
            "max_ordered_vector_absolute_error": replay_max,
            "tolerance": 0.0001,
            "passed": replay_max <= 0.0001,
        },
        "primary_gate": {
            "predictive_shortcut_passed": predictive_gate,
            "candidate_macro_error": candidate_error,
            "groups_within_tolerance": within,
            "required_groups_within_tolerance": 5,
            "tolerance": 0.5,
            "candidate_better_than_training_mean": candidate_error
            < float(training_mean["macro_error"]),
            "candidate_better_than_target_permutation": candidate_error
            < float(target_permutation["evaluation"]["macro_error"]),
            "candidate_better_than_layer12_persistence": candidate_error
            < float(persistence["macro_error"]),
            "candidate_better_than_flat_feature_ablation": candidate_error
            < float(flat_ablation["evaluation"]["macro_error"]),
        },
        "selection_audit": {
            "selection_role": "shortcut_calibration",
            "evaluation_role": "primary_evaluation",
            "evaluation_used_for_selection": False,
            "post_selection_refit_performed": False,
            "all_penalties_reported": True,
        },
        "replication_opened": False,
        "population_inference_authorized": False,
        "claim_classification": "exact_roster_primary_result_pending_resource_profile_gate",
    }


def build_cost_ledger(
    records: Sequence[Mapping[str, Any]], analysis: Mapping[str, Any]
) -> dict[str, Any]:
    by_role: dict[str, list[Mapping[str, Any]]] = {
        role: [row for row in records if row.get("role") == role]
        for role in GENERATED_ROLE_COUNTS
    }

    def total(rows: Sequence[Mapping[str, Any]], field: str) -> float:
        return float(sum(float(row[field]) for row in rows))

    train_calibration = (
        by_role["shortcut_training"] + by_role["shortcut_calibration"]
    )
    primary = by_role["primary_evaluation"]
    source_acquisition = total(train_calibration, "baseline_total_flops")
    training_frame = total(train_calibration, "shortcut_frame_flops")
    primary_baseline_six = total(primary, "baseline_total_flops")
    primary_frame_six = total(primary, "shortcut_frame_flops")
    design, output, penalties = 5, 4, 5
    fit_one = 2 * 15 * design * design + (2 / 3) * design**3 + 2 * 15 * design * output + 2 * design * design * output
    fit_all = penalties * fit_one
    calibration_inference = 2 * penalties * 9 * design * output
    primary_inference_six = 2 * 6 * design * output
    shortcut_fixed = source_acquisition + training_frame + fit_all + calibration_inference
    shortcut_variable_six = primary_frame_six + primary_inference_six
    baseline_sixty = primary_baseline_six * 10.0
    shortcut_sixty = shortcut_fixed + shortcut_variable_six * 10.0
    gain = math.log(baseline_sixty / shortcut_sixty)
    average_baseline = primary_baseline_six / 6.0
    average_shortcut_variable = shortcut_variable_six / 6.0
    denominator = average_baseline - average_shortcut_variable
    break_even = shortcut_fixed / denominator if denominator > 0 else None
    predictive = bool(analysis["primary_gate"]["predictive_shortcut_passed"])
    cold_pass = bool(predictive and gain > 0.0)
    return {
        "schema_version": COST_SCHEMA_VERSION,
        "estimator_version": "g4_affine_ridge_and_g3r_transformer_components.v0.1",
        "primary_unit": "flop_estimate",
        "component_rows": [
            {"component": "training_and_calibration_target_generation", "flop_estimate": source_acquisition},
            {"component": "training_and_calibration_frame_construction", "flop_estimate": training_frame},
            {"component": "five_ridge_fits", "flop_estimate": fit_all},
            {"component": "five_penalty_calibration_inference", "flop_estimate": calibration_inference},
            {"component": "six_primary_frame_constructions", "flop_estimate": primary_frame_six},
            {"component": "six_selected_ridge_inferences", "flop_estimate": primary_inference_six},
            {"component": "six_primary_direct_baselines", "flop_estimate": primary_baseline_six},
        ],
        "resource_profiles": [
            {
                "profile_id": "cold_start_fully_burdened_recurring_60",
                "query_count": 60,
                "eligibility_status": "eligible",
                "baseline_flop_estimate": baseline_sixty,
                "shortcut_flop_estimate": shortcut_sixty,
                "shortcut_gain": gain,
                "break_even_query_count": break_even,
                "predictive_shortcut_required": True,
                "profile_gate_passed": cold_pass,
                "claim_status": (
                    "candidate_reducibility_cold_start_recurring_60"
                    if cold_pass
                    else "cold_start_cost_or_prediction_limited"
                ),
            },
            {
                "profile_id": "independent_upstream_byproduct_incremental_6",
                "query_count": 6,
                "eligibility_status": "unavailable_g4_requested_generation",
                "baseline_flop_estimate": primary_baseline_six,
                "shortcut_flop_estimate": None,
                "shortcut_gain": None,
                "break_even_query_count": None,
                "predictive_shortcut_required": True,
                "profile_gate_passed": False,
                "claim_status": "byproduct_profile_ineligible",
            },
        ],
        "both_profiles_reported": True,
        "profiles_blended": False,
        "cold_start_profile_passed": cold_pass,
        "byproduct_profile_available": False,
        "wall_time_memory_io_storage_combined_with_flops": False,
        "claim_classification": "profile_conditioned_exact_roster_cost_result",
    }


def _artifact_hashes(package_dir: Path) -> dict[str, dict[str, Any]]:
    return {
        role: {
            "path": relative,
            "sha256": sha256_file(package_dir / relative),
            "size_bytes": (package_dir / relative).stat().st_size,
        }
        for role, relative in PACKAGE_PATHS.items()
    }


def _finding(analysis: Mapping[str, Any], cost: Mapping[str, Any]) -> str:
    if cost["cold_start_profile_passed"]:
        return "candidate_reducibility_cold_start_recurring_60"
    gate = analysis["primary_gate"]
    if gate["predictive_shortcut_passed"]:
        return "predictive_shortcut_only"
    if gate["groups_within_tolerance"] < gate["required_groups_within_tolerance"]:
        return "coverage_limited"
    if gate["candidate_macro_error"] > gate["tolerance"]:
        return "accuracy_limited"
    if not gate["candidate_better_than_target_permutation"]:
        return "control_equivalent"
    return "no_observed_shortcut"


def validate_local_package(
    *, package_dir: Path, protocol_path: Path
) -> dict[str, Any]:
    expected_files = set(PACKAGE_PATHS.values()) | {"package_manifest.json"}
    observed_files = {
        path.relative_to(package_dir).as_posix()
        for path in package_dir.rglob("*")
        if path.is_file()
    }
    if observed_files != expected_files:
        raise ValueError("local G4 package file set is not exact")
    manifest = load_json(package_dir / "package_manifest.json")
    protocol = load_json(protocol_path)
    if (
        manifest.get("schema_version") != MANIFEST_SCHEMA_VERSION
        or manifest.get("protocol_sha256") != sha256_file(protocol_path)
        or manifest.get("one_shot_run_id")
        != protocol["authorization"]["one_shot_run_id"]
        or manifest.get("replication_opened") is not False
        or manifest.get("complete") is not True
    ):
        raise ValueError("local G4 package manifest boundary drifted")
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, Mapping) or set(artifacts) != set(PACKAGE_PATHS):
        raise ValueError("local G4 package artifact map is incomplete")
    for role, relative in PACKAGE_PATHS.items():
        path = package_dir / relative
        item = artifacts[role]
        if (
            item.get("path") != relative
            or item.get("sha256") != sha256_file(path)
            or item.get("size_bytes") != path.stat().st_size
        ):
            raise ValueError(f"local G4 artifact binding failed: {role}")
    records = _load_jsonl(package_dir / PACKAGE_PATHS["records"])
    expected_result = analyze_records(records)
    expected_cost = build_cost_ledger(records, expected_result)
    expected_result["finding"] = _finding(expected_result, expected_cost)
    expected_result["evidence_stage"] = "E2"
    expected_result["claim_scope"] = (
        "exact frozen Pythia 410M 34-group roster with six-group primary; "
        "replication unopened; no transfer, scaling, allometry, mechanism, or resonance claim"
    )
    if canonical_json_sha256(expected_result) != canonical_json_sha256(
        load_json(package_dir / PACKAGE_PATHS["primary_result"])
    ):
        raise ValueError("local G4 primary analysis replay disagrees")
    if canonical_json_sha256(expected_cost) != canonical_json_sha256(
        load_json(package_dir / PACKAGE_PATHS["cost_ledger"])
    ):
        raise ValueError("local G4 cost replay disagrees")
    return {
        "valid": True,
        "finding": expected_result["finding"],
        "scientific_gate_passed": expected_cost["cold_start_profile_passed"],
        "replication_opened": False,
    }


def build_package(args: argparse.Namespace) -> tuple[Path, bool]:
    repo_root = Path(args.repo_root).resolve()
    consumer_repo_root = Path(args.consumer_repo_root).resolve()
    protocol_path = Path(args.protocol).resolve()
    preflight_path = Path(args.preflight).resolve()
    attestation_package = Path(args.attestation_package).resolve()
    output_dir = Path(args.output_dir).resolve()
    hf_hub_cache = Path(args.hf_hub_cache).expanduser().resolve()
    for path in (output_dir, hf_hub_cache, attestation_package):
        assert_path_outside_repo(path, repo_root)
    assert_path_outside_repo(output_dir, consumer_repo_root)
    protocol = load_json(protocol_path)
    preflight = load_json(preflight_path)
    binding = validate_execution_binding(
        protocol=protocol,
        protocol_path=protocol_path,
        preflight=preflight,
        preflight_path=preflight_path,
        repo_root=repo_root,
        consumer_repo_root=consumer_repo_root,
        attestation_package=attestation_package,
    )
    run_id = binding["one_shot_run_id"]
    attempt_path = output_dir.parent / f"{output_dir.name}.{run_id}.attempt.json"
    failure_path = output_dir.parent / f"{output_dir.name}.{run_id}.failure.json"
    if output_dir.exists() or attempt_path.exists() or failure_path.exists():
        raise FileExistsError("one-shot output, attempt, or failure receipt already exists")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    roster, assignments = build_roster_and_assignments(repo_root, protocol)
    assignment_lock = {
        "schema_version": "sno.system_resonance_g4_split_assignment_lock.v0.1",
        "protocol_id": protocol["protocol_id"],
        "protocol_sha256": binding["protocol_sha256"],
        "one_shot_run_id": run_id,
        "created_at": utc_now(),
        "locked_before_model_load": True,
        "roster": roster,
        "roster_sha256": canonical_json_sha256(roster),
        "assignments": assignments,
        "assignment_sha256": canonical_json_sha256(assignments),
        "replication_group_ids": [
            row["group_id"] for row in assignments if row["role"] == "replication"
        ],
        "replication_authorized": False,
    }
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.partial-", dir=output_dir.parent)
    )
    model: Any = None
    started_at = utc_now()
    phase_seconds: dict[str, float] = {}
    try:
        write_json(staging / PACKAGE_PATHS["assignment_lock"], assignment_lock)
        write_json_atomic_new(
            attempt_path,
            {
                "schema_version": "sno.system_resonance_g4_one_shot_attempt.v0.1",
                "one_shot_run_id": run_id,
                "protocol_sha256": binding["protocol_sha256"],
                "attempt_started_at": utc_now(),
                "authorization_consumed": True,
                "model_load_attempted_after_receipt": True,
                "retry_under_same_protocol_authorized": False,
            },
        )

        model_identity = protocol["model_identity"]
        snapshot = model_cache_snapshot_path(
            hf_hub_cache, model_identity["model_id"], model_identity["revision"]
        )
        if not snapshot.is_dir():
            raise RuntimeError(f"frozen local model snapshot is missing: {snapshot}")
        started = time.perf_counter()
        tokenizer = AutoTokenizer.from_pretrained(
            model_identity["model_id"],
            revision=model_identity["revision"],
            cache_dir=str(hf_hub_cache),
            local_files_only=True,
        )
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_identity["model_id"],
            revision=model_identity["revision"],
            cache_dir=str(hf_hub_cache),
            local_files_only=True,
        )
        model.to("cpu")
        model.eval()
        phase_seconds["model_load"] = _phase_seconds(started)

        metric_protocol = {
            "producer_binding": {"model_key": "pythia410m"},
            "target_record_contract": {
                "metric_family_order": protocol["frozen_design"]["metric_family_order"],
                "component_mapping": [
                    {"metric_family": "projection_shadow", "canonical_metric_id": "PS"},
                    {"metric_family": "structural_observability", "canonical_metric_id": "SO"},
                    {"metric_family": "local_geometry_distortion", "canonical_metric_id": "LGD"},
                    {"metric_family": "observer_metric_error", "canonical_metric_id": "PSE"},
                ],
            },
        }
        baseline_parameter_count = _model_parameter_count(model)
        records: list[dict[str, Any]] = []
        generation_seconds = 0.0
        replay_seconds = 0.0
        for assignment in assignments:
            if assignment["role"] == "replication":
                continue
            prompt_set = load_prompt_set(repo_root, assignment["prompt_set_id"])
            encoded = tokenizer(prompt_set.prompt_texts, return_tensors="pt", padding=True)
            attention_mask = encoded["attention_mask"]
            position_ids = torch.arange(encoded["input_ids"].shape[1]).unsqueeze(0)
            started = time.perf_counter()
            with torch.inference_mode():
                outputs = model(**encoded, output_hidden_states=True, use_cache=False)
            generation_seconds += _phase_seconds(started)
            layer12 = outputs.hidden_states[12].detach()
            layer24 = outputs.hidden_states[24].detach()
            input_vector, input_metadata = ordered_target_metric_vector(
                full_sequence_state=layer12,
                attention_mask=attention_mask,
                prompt_set=prompt_set,
                protocol=metric_protocol,
            )
            target_vector, target_metadata = ordered_target_metric_vector(
                full_sequence_state=layer24,
                attention_mask=attention_mask,
                prompt_set=prompt_set,
                protocol=metric_protocol,
            )
            started = time.perf_counter()
            with torch.inference_mode():
                replay = direct_replay_layer12_to24(
                    model=model,
                    layer12_state=layer12,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                )
            replay_seconds += _phase_seconds(started)
            replay_vector, _ = ordered_target_metric_vector(
                full_sequence_state=replay,
                attention_mask=attention_mask,
                prompt_set=prompt_set,
                protocol=metric_protocol,
            )
            state_error = float(torch.max(torch.abs(replay - layer24)))
            vector_error = max(
                abs(left - right)
                for left, right in zip(target_vector, replay_vector, strict=True)
            )
            final_layer12 = select_final_non_padding_token(layer12, attention_mask).float()
            flat_features = [
                float(len(prompt_set.prompt_ids)),
                float(torch.linalg.vector_norm(final_layer12, dim=1).mean()),
                float(baseline_parameter_count),
                12.0,
            ]
            entries = _cost_entries(
                group_id=assignment["group_id"],
                prompt_count=len(prompt_set.prompt_ids),
                active_token_count=int(attention_mask.sum()),
                hidden_width=int(model.config.hidden_size),
                pair_count=int(target_metadata["distance_summary"]["pair_count"]),
                baseline_parameter_count=baseline_parameter_count,
            )
            baseline_flops = sum(
                int(item["flop_estimate"])
                for item in entries
                if item["component"] in {"baseline_execution", "baseline_verification"}
            )
            frame_flops = next(
                int(item["flop_estimate"])
                for item in entries
                if item["component"] == "shortcut_frame_construction"
            )
            records.append(
                {
                    "schema_version": RECORD_SCHEMA_VERSION,
                    "group_id": assignment["group_id"],
                    "prompt_set_id": prompt_set.prompt_set_id,
                    "prompt_set_sha256": prompt_set.checksum,
                    "role": assignment["role"],
                    "assignment_sha256": assignment["assignment_sha256"],
                    "member_prompt_ids": list(prompt_set.prompt_ids),
                    "input_vector": input_vector,
                    "target_vector": target_vector,
                    "direct_replay_vector": replay_vector,
                    "flat_feature_vector": flat_features,
                    "input_metric_metadata": input_metadata,
                    "target_metric_metadata": target_metadata,
                    "direct_replay_state_max_absolute_error": state_error,
                    "direct_replay_vector_max_absolute_error": vector_error,
                    "direct_replay_fidelity_passed": state_error <= 0.0001
                    and vector_error <= 0.0001,
                    "baseline_total_flops": baseline_flops,
                    "shortcut_frame_flops": frame_flops,
                    "prompt_text_persisted": False,
                    "raw_hidden_state_persisted": False,
                }
            )
            del outputs, layer12, layer24, replay
        phase_seconds["record_generation"] = generation_seconds
        phase_seconds["direct_replay"] = replay_seconds
        if dict(Counter(row["role"] for row in records)) != GENERATED_ROLE_COUNTS:
            raise RuntimeError("generated role counts drifted")
        if any(not row["direct_replay_fidelity_passed"] for row in records):
            raise RuntimeError("direct replay fidelity failed before shortcut analysis")

        started = time.perf_counter()
        analysis = analyze_records(records)
        cost = build_cost_ledger(records, analysis)
        finding = _finding(analysis, cost)
        analysis["finding"] = finding
        analysis["evidence_stage"] = "E2"
        analysis["claim_scope"] = (
            "exact frozen Pythia 410M 34-group roster with six-group primary; "
            "replication unopened; no transfer, scaling, allometry, mechanism, or resonance claim"
        )
        phase_seconds["shortcut_and_primary_analysis"] = _phase_seconds(started)

        started = time.perf_counter()
        write_jsonl(staging / PACKAGE_PATHS["records"], records)
        write_json(staging / PACKAGE_PATHS["primary_result"], analysis)
        write_json(staging / PACKAGE_PATHS["cost_ledger"], cost)
        checks = {
            "schema_version": CHECKS_SCHEMA_VERSION,
            "required_check_ids": REQUIRED_CHECK_IDS,
            "checks": [
                {"check_id": check_id, "status": "pass"}
                for check_id in REQUIRED_CHECK_IDS
            ],
            "all_required_checks_passed": True,
            "replication_opened": False,
            "one_shot_run_id": run_id,
        }
        write_json(staging / PACKAGE_PATHS["checks"], checks)
        write_json(
            staging / PACKAGE_PATHS["provenance"],
            {
                "schema_version": "sno.system_resonance_g4_provenance.v0.1",
                "one_shot_run_id": run_id,
                "protocol_sha256": binding["protocol_sha256"],
                "preflight_sha256": binding["preflight_sha256"],
                "producer_commit": binding["producer_commit"],
                "producer_worktree_clean": True,
                "consumer_commit": protocol["source_bindings"]["consumer"]["merged_commit"],
                "model_attestation_manifest_sha256": protocol["model_snapshot_binding"]["manifest_sha256"],
                "python": platform.python_version(),
                "torch": torch.__version__,
                "numpy": np.__version__,
                "offline_execution": True,
            },
        )
        peak_rss, peak_rss_unit = _peak_rss()
        write_json(
            staging / PACKAGE_PATHS["telemetry"],
            {
                "schema_version": TELEMETRY_SCHEMA_VERSION,
                "started_at": started_at,
                "completed_at": utc_now(),
                "phase_seconds": phase_seconds,
                "resources": {
                    "peak_rss": peak_rss,
                    "peak_rss_unit": peak_rss_unit,
                    "device": "cpu",
                    "precision": "float32_model_native_execution",
                    "generated_group_count": len(records),
                    "primary_group_count": 6,
                    "replication_group_count_opened": 0,
                },
                "raw_prompts_logits_or_hidden_states_persisted": False,
                "wall_time_memory_io_storage_combined_with_flops": False,
            },
        )
        phase_seconds["artifact_write"] = _phase_seconds(started)
        manifest = {
            "schema_version": MANIFEST_SCHEMA_VERSION,
            "package_schema_version": PACKAGE_SCHEMA_VERSION,
            "package_id": f"g4-execution-{uuid.uuid4()}",
            "one_shot_run_id": run_id,
            "protocol_id": protocol["protocol_id"],
            "protocol_sha256": binding["protocol_sha256"],
            "created_at": started_at,
            "completed_at": utc_now(),
            "artifacts": _artifact_hashes(staging),
            "generated_group_count": len(records),
            "primary_group_count": 6,
            "replication_opened": False,
            "finding": finding,
            "scientific_gate_passed": cost["cold_start_profile_passed"],
            "complete": True,
            "atomic_publish": True,
            "manifest_written_last": True,
            "authorization_consumed": True,
            "retry_under_same_protocol_authorized": False,
            "evidence_stage": "E2",
            "claims_not_supported": protocol["claims_not_supported"],
        }
        write_json(staging / "package_manifest.json", manifest)
        local_validation = validate_local_package(
            package_dir=staging,
            protocol_path=protocol_path,
        )
        if not local_validation["valid"]:
            raise RuntimeError("producer-local G4 package validation failed")
        os.replace(staging, output_dir)
        print(
            json.dumps(
                {
                    "package_dir": str(output_dir),
                    "package_id": manifest["package_id"],
                    "one_shot_run_id": run_id,
                    "finding": finding,
                    "scientific_gate_passed": manifest["scientific_gate_passed"],
                    "replication_opened": False,
                },
                indent=2,
                sort_keys=True,
            )
        )
        return output_dir, bool(manifest["scientific_gate_passed"])
    except Exception as error:
        failure = {
            "schema_version": "sno.system_resonance_g4_execution_failure.v0.1",
            "one_shot_run_id": run_id,
            "protocol_sha256": binding["protocol_sha256"],
            "failed_at": utc_now(),
            "error_type": error.__class__.__name__,
            "error_message": str(error),
            "authorization_consumed": attempt_path.exists(),
            "retry_under_same_protocol_authorized": False,
            "atomic_package_published": False,
            "replication_opened": False,
            "scientific_falsifier": False,
        }
        try:
            write_json_atomic_new(failure_path, failure)
        except OSError:
            pass
        raise
    finally:
        if model is not None:
            del model
        if staging.exists():
            shutil.rmtree(staging)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Execute the one-shot Pythia 410M G4 affine-ridge primary trial."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--consumer-repo-root", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--preflight", type=Path, required=True)
    parser.add_argument("--attestation-package", type=Path, required=True)
    parser.add_argument("--hf-hub-cache", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser


def main(argv: Sequence[str] | None = None) -> None:
    _, passed = build_package(build_parser().parse_args(argv))
    if not passed:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
