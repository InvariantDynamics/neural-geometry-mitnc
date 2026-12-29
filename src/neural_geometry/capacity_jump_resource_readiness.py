from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.capacity_jump_analysis_runner_contract import (
    CONTRACT_CANONICAL_SHA256 as ANALYSIS_CONTRACT_SHA256,
    CONTRACT_ID as ANALYSIS_CONTRACT_ID,
    CONTRACT_PATH as ANALYSIS_CONTRACT_PATH,
)
from neural_geometry.capacity_jump_preregistration import (
    MODEL_REGISTRY_CANONICAL_SHA256,
    MODEL_REGISTRY_PATH,
    SPEC_CANONICAL_SHA256 as PREREGISTRATION_SHA256,
    SPEC_PATH as PREREGISTRATION_PATH,
)
from neural_geometry.cli_validation import emit_validation_result


SCHEMA_VERSION = "sno.neural_geometry_capacity_jump_resource_readiness_amendment.v1"
VALIDATION_SCHEMA_VERSION = (
    "sno.neural_geometry_capacity_jump_resource_readiness_amendment_validation.v1"
)
AMENDMENT_ID = "neural_geometry_capacity_jump_resource_readiness_amendment_v1"
EVIDENCE_CLASS = "PREEXECUTION_RESOURCE_CONTRACT_CORRECTION"
CLAIM_CLASSIFICATION = (
    "resource_gate_correction_not_model_load_inference_pocket_or_scientific_evidence"
)
AMENDMENT_PATH = Path(
    "protocols/measurement_contracts/"
    "neural_geometry_capacity_jump_resource_readiness_amendment_v1.json"
)
AMENDMENT_CANONICAL_SHA256 = (
    "525999ee509a0a69a7390b22c51d45ea4d892cf84b40e387552ac5ab791b81ba"
)
GIB = 1024**3

LOAD_CALIBRATION_SCHEMA_VERSION = (
    "sno.neural_geometry_capacity_jump_load_calibration_receipt.v1"
)
LOAD_CALIBRATION_MANIFEST_SCHEMA_VERSION = (
    "sno.neural_geometry_capacity_jump_load_calibration_manifest.v1"
)
LOAD_CALIBRATION_VALIDATION_SCHEMA_VERSION = (
    "sno.neural_geometry_capacity_jump_load_calibration_validation.v1"
)
LOAD_CALIBRATION_FILENAME = "capacity_jump_load_calibration.json"
LOAD_CALIBRATION_MANIFEST_FILENAME = "capacity_jump_load_calibration_manifest.json"
LOAD_CALIBRATION_PACKAGE_FILES = {
    LOAD_CALIBRATION_FILENAME,
    LOAD_CALIBRATION_MANIFEST_FILENAME,
}
LOAD_CALIBRATION_AUTHORIZATION_FLAG = "--authorize-capacity-jump-load-calibration"
LOAD_CALIBRATOR_IMPLEMENTATION_ID = "neural_geometry_capacity_jump_load_calibrator_v1"

MODEL_WEIGHT_CONTRACT: dict[str, dict[str, Any]] = {
    "pythia410m": {
        "model_id": "EleutherAI/pythia-410m-deduped",
        "revision": "c4fc8d586d62df497f1f9b69d66d3ca419992d3e",
        "selected_format": "safetensors_single_file",
        "selected_weight_files": [
            {"path": "model.safetensors", "size_bytes": 911373632}
        ],
        "excluded_alternate_weight_files": [
            {"path": "pytorch_model.bin", "size_bytes": 911449213}
        ],
        "selected_weight_bytes": 911373632,
        "physical_memory_screen_minimum_bytes": 911373632 + 8 * GIB,
    },
    "pythia12b": {
        "model_id": "EleutherAI/pythia-12b-deduped",
        "revision": "39c1bd94f9dbe4ebd1d191f364cb33a2e5c47707",
        "selected_format": "pytorch_bin_sharded_indexed",
        "selected_weight_files": [
            {"path": "pytorch_model-00001-of-00003.bin", "size_bytes": 9811493183},
            {"path": "pytorch_model-00002-of-00003.bin", "size_bytes": 9925895489},
            {"path": "pytorch_model-00003-of-00003.bin", "size_bytes": 4105939923},
        ],
        "excluded_alternate_weight_files": [],
        "selected_weight_bytes": 23843328595,
        "physical_memory_screen_minimum_bytes": 23843328595 + 8 * GIB,
    },
}

PROHIBITED_FIELDS = {
    "activation",
    "activations",
    "hidden_state",
    "hidden_states",
    "logit",
    "logits",
    "metric_values",
    "model_output",
    "prompt_text",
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


def build_resource_readiness_amendment(
    *, analysis_contract: dict[str, Any], preregistration: dict[str, Any], model_registry: dict[str, Any]
) -> dict[str, Any]:
    if canonical_json_sha256(analysis_contract) != ANALYSIS_CONTRACT_SHA256:
        raise ValueError("resource amendment requires the frozen analysis contract")
    if canonical_json_sha256(preregistration) != PREREGISTRATION_SHA256:
        raise ValueError("resource amendment requires the frozen preregistration")
    if canonical_json_sha256(model_registry) != MODEL_REGISTRY_CANONICAL_SHA256:
        raise ValueError("resource amendment requires the frozen model registry")
    return {
        "schema_version": SCHEMA_VERSION,
        "amendment_id": AMENDMENT_ID,
        "evidence_class": EVIDENCE_CLASS,
        "claim_classification": CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "upstream_bindings": {
            "preregistration": {
                "path": str(PREREGISTRATION_PATH),
                "canonical_sha256": PREREGISTRATION_SHA256,
            },
            "analysis_runner_contract": {
                "path": str(ANALYSIS_CONTRACT_PATH),
                "contract_id": ANALYSIS_CONTRACT_ID,
                "canonical_sha256": ANALYSIS_CONTRACT_SHA256,
            },
            "model_registry": {
                "path": str(MODEL_REGISTRY_PATH),
                "canonical_sha256": MODEL_REGISTRY_CANONICAL_SHA256,
            },
        },
        "amendment_scope": {
            "changes_scientific_hypothesis": False,
            "changes_models_or_revisions": False,
            "changes_prompts_controls_layers_endpoints_or_gates": False,
            "changes_multiplicity_or_inference": False,
            "changes_only_resource_accounting_and_preexecution_readiness": True,
            "reason": (
                "preexecution hardware audit found alternate-format double counting for "
                "Pythia 410M and an impossible available-memory threshold for the exact "
                "Pythia 12B snapshot on both intended hosts"
            ),
            "experiment_payload_or_capacity_result_used": False,
            "prior_smoke_outputs_used_to_select_numeric_thresholds": False,
        },
        "loader_selected_weight_contract": {
            "selection_order": [
                "indexed_safetensors_weight_map",
                "single_model_safetensors",
                "indexed_pytorch_bin_weight_map",
                "single_pytorch_model_bin",
            ],
            "one_serialization_format_counted": True,
            "alternate_serialization_files_excluded": True,
            "index_weight_map_paths_deduplicated": True,
            "weight_contents_read": False,
            "models": [MODEL_WEIGHT_CONTRACT[key] | {"model_key": key} for key in MODEL_WEIGHT_CONTRACT],
        },
        "metadata_physical_feasibility_screen": {
            "formula": "selected_loader_weight_bytes_plus_8_GiB",
            "purpose": "eligibility_for_instrumented_load_only_calibration",
            "passing_screen_authorizes_model_load": False,
            "passing_screen_authorizes_capacity_execution": False,
            "physical_memory_source": "sysctl_hw_memsize",
        },
        "instrumented_load_only_calibration_contract": {
            "separate_explicit_authorization_required": True,
            "required_flag": LOAD_CALIBRATION_AUTHORIZATION_FLAG,
            "model_order": ["pythia410m", "pythia12b"],
            "fresh_child_process_per_model": True,
            "one_model_resident_at_a_time": True,
            "local_files_only": True,
            "network_access": "forbidden",
            "tokenizer_load_required": False,
            "prompt_access": "forbidden",
            "forward_passes": 0,
            "model_inference": "forbidden",
            "activation_or_logit_generation": "forbidden",
            "preload_available_memory_floor_gib": 8,
            "baseline_swap_used_bytes_required": 0,
            "runtime_available_memory_floor_gib": 8,
            "swap_delta_bytes_maximum": 0,
            "post_child_available_memory_minimum_fraction_of_preload": 0.9,
            "child_exit_required": True,
            "peak_child_rss_recorded": True,
            "preload_after_load_and_post_exit_memory_recorded": True,
            "automatic_retry": "forbidden",
            "failure_receipt_preserved": True,
            "scientific_one_shot_consumed": False,
        },
        "live_execution_resource_binding": {
            "passing_exact_load_calibration_package_required": True,
            "same_host_model_and_physical_memory_required": True,
            "same_model_revision_weight_files_and_sizes_required": True,
            "same_torch_transformers_and_device_required": True,
            "current_swap_used_bytes_must_not_exceed_calibration_preload": True,
            "current_available_memory_minimum_fraction_of_calibration_preload": 0.9,
            "runtime_available_memory_floor_gib": 8,
            "runtime_swap_delta_bytes_maximum": 0,
            "post_child_available_memory_minimum_fraction_of_preload": 0.9,
            "resource_stop_action": "abort_preserve_receipt_and_require_new_explicit_decision",
        },
        "supersession": {
            "supersedes_preregistration_resource_field": (
                "resource_stop_contract.preload_available_memory_minimum"
            ),
            "supersedes_analysis_resource_fields": [
                "resource_preflight_contract.declared_model_weight_bytes_source",
                "resource_preflight_contract.preload_available_memory_minimum",
            ],
            "all_other_upstream_fields_remain_frozen": True,
        },
        "execution_boundary": {
            "contract_only": True,
            "model_cache_read": False,
            "hardware_memory_read": False,
            "model_load_authorized": False,
            "model_inference_authorized": False,
            "capacity_one_shot_authorized": False,
            "stage2g_role_reopened": False,
            "next_authorized_artifact": (
                "guarded_instrumented_load_only_calibration_implementation_and_synthetic_conformance"
            ),
        },
        "limitations": [
            "metadata feasibility is not evidence that a model can load or run safely",
            "a load-only calibration is not inference or scientific evidence",
            "historical 12B smoke manifests lack peak RSS and swap telemetry and cannot substitute for calibration",
            "this amendment does not authorize a capacity-jump execution",
        ],
    }


def validate_resource_readiness_amendment(
    payload: dict[str, Any], *, analysis_contract: dict[str, Any], preregistration: dict[str, Any], model_registry: dict[str, Any]
) -> dict[str, Any]:
    expected = build_resource_readiness_amendment(
        analysis_contract=analysis_contract,
        preregistration=preregistration,
        model_registry=model_registry,
    )
    errors: list[str] = []
    if PROHIBITED_FIELDS.intersection(_iter_field_names(payload)):
        errors.append("resource_amendment_contains_result_or_payload_fields")
    if payload != expected:
        errors.append("resource_amendment_does_not_match_frozen_builder")
    digest = canonical_json_sha256(payload)
    if AMENDMENT_CANONICAL_SHA256 != "TO_BE_FROZEN" and digest != AMENDMENT_CANONICAL_SHA256:
        errors.append("resource_amendment_canonical_sha256_mismatch")
    boundary = payload.get("execution_boundary", {})
    if any(
        boundary.get(key) is not False
        for key in (
            "model_cache_read",
            "hardware_memory_read",
            "model_load_authorized",
            "model_inference_authorized",
            "capacity_one_shot_authorized",
            "stage2g_role_reopened",
        )
    ):
        errors.append("resource_amendment_execution_boundary_mismatch")
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "amendment_id": payload.get("amendment_id"),
        "canonical_sha256": digest,
        "model_cache_read": False,
        "hardware_memory_read": False,
        "model_loaded": False,
        "model_inference_used": False,
        "capacity_one_shot_authorized": False,
        "stage2g_role_reopened": False,
        "scientific_claim_ready": False,
        "next_step": expected["execution_boundary"]["next_authorized_artifact"],
    }


def _index_weight_files(snapshot_path: Path, index_name: str) -> list[str]:
    index_path = snapshot_path / index_name
    if not index_path.is_file():
        return []
    index = load_json_object(index_path)
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError(f"invalid model weight map: {index_name}")
    files = sorted({str(value) for value in weight_map.values()})
    if any(Path(filename).name != filename for filename in files):
        raise ValueError("model weight map must contain snapshot-local filenames")
    return files


def select_model_weight_files(snapshot_path: Path) -> tuple[str, list[Path]]:
    if snapshot_path.is_symlink() or not snapshot_path.is_dir():
        raise ValueError("model snapshot must be a non-symlink directory")
    safetensor_shards = _index_weight_files(snapshot_path, "model.safetensors.index.json")
    if safetensor_shards:
        selection = ("safetensors_sharded_indexed", safetensor_shards)
    elif (snapshot_path / "model.safetensors").is_file():
        selection = ("safetensors_single_file", ["model.safetensors"])
    else:
        pytorch_shards = _index_weight_files(snapshot_path, "pytorch_model.bin.index.json")
        if pytorch_shards:
            selection = ("pytorch_bin_sharded_indexed", pytorch_shards)
        elif (snapshot_path / "pytorch_model.bin").is_file():
            selection = ("pytorch_bin_single_file", ["pytorch_model.bin"])
        else:
            raise ValueError("model snapshot contains no supported loader-selected weights")
    paths = [snapshot_path / filename for filename in selection[1]]
    if any(path.is_symlink() and not path.exists() for path in paths):
        raise ValueError("loader-selected model weight file has a broken symlink")
    if any(not path.is_file() for path in paths):
        raise ValueError("loader-selected model weight file is missing")
    return selection[0], paths


def selected_model_weight_receipt(snapshot_path: Path) -> dict[str, Any]:
    selected_format, paths = select_model_weight_files(snapshot_path)
    files = [{"path": path.name, "size_bytes": path.stat().st_size} for path in paths]
    selected_bytes = sum(row["size_bytes"] for row in files)
    return {
        "selected_format": selected_format,
        "selected_weight_files": files,
        "selected_weight_bytes": selected_bytes,
        "physical_memory_screen_minimum_bytes": selected_bytes + 8 * GIB,
    }


def validate_snapshot_against_weight_contract(
    snapshot_path: Path, *, model_key: str
) -> dict[str, Any]:
    if model_key not in MODEL_WEIGHT_CONTRACT:
        raise ValueError("unknown capacity-jump model key")
    observed = selected_model_weight_receipt(snapshot_path)
    expected = {
        key: MODEL_WEIGHT_CONTRACT[model_key][key]
        for key in (
            "selected_format",
            "selected_weight_files",
            "selected_weight_bytes",
            "physical_memory_screen_minimum_bytes",
        )
    }
    if observed != expected:
        raise ValueError(f"{model_key} loader-selected weight contract mismatch")
    return observed


def _validate_finite_nonnegative_int(value: object, *, field: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{field} must be a nonnegative integer")
    return value


def validate_load_calibration_receipt(receipt: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if receipt.get("schema_version") != LOAD_CALIBRATION_SCHEMA_VERSION:
        errors.append("load_calibration_schema_version_mismatch")
    if receipt.get("resource_amendment_id") != AMENDMENT_ID:
        errors.append("load_calibration_amendment_id_mismatch")
    if receipt.get("resource_amendment_sha256") != AMENDMENT_CANONICAL_SHA256:
        errors.append("load_calibration_amendment_sha256_mismatch")
    if receipt.get("calibrator_implementation_id") != LOAD_CALIBRATOR_IMPLEMENTATION_ID:
        errors.append("load_calibration_implementation_id_mismatch")
    if receipt.get("model_order") != ["pythia410m", "pythia12b"]:
        errors.append("load_calibration_model_order_mismatch")
    outcome_status = receipt.get("outcome_status")
    if outcome_status not in {"PASS", "FAIL_OPERATIONAL"}:
        errors.append("load_calibration_outcome_status_mismatch")
    synthetic_only = receipt.get("synthetic_only")
    if synthetic_only not in {True, False}:
        errors.append("load_calibration_synthetic_boundary_missing")
    expected_classification = (
        (
            "SYNTHETIC_LOAD_CALIBRATOR_SOFTWARE_CONFORMANCE",
            "synthetic_resource_receipt_not_model_or_scientific_evidence",
        )
        if synthetic_only is True
        else (
            "INSTRUMENTED_CAPACITY_JUMP_LOAD_ONLY_CALIBRATION"
            if outcome_status == "PASS"
            else "CAPACITY_JUMP_LOAD_CALIBRATION_OPERATIONAL_FAILURE",
            (
                "load_only_resource_evidence_not_inference_or_scientific_evidence"
                if outcome_status == "PASS"
                else "load_calibration_failure_not_model_or_scientific_evidence"
            ),
        )
    )
    if receipt.get("evidence_class") != expected_classification[0]:
        errors.append("load_calibration_evidence_class_mismatch")
    if receipt.get("claim_classification") != expected_classification[1]:
        errors.append("load_calibration_claim_classification_mismatch")
    rows = receipt.get("model_receipts")
    if not isinstance(rows, list):
        errors.append("load_calibration_model_receipts_mismatch")
        rows = []
    observed_order = [row.get("model_key") for row in rows]
    if outcome_status == "PASS" and observed_order != ["pythia410m", "pythia12b"]:
        errors.append("load_calibration_model_receipts_mismatch")
    if outcome_status == "FAIL_OPERATIONAL" and observed_order != [
        "pythia410m",
        "pythia12b",
    ][: len(observed_order)]:
        errors.append("load_calibration_partial_model_order_mismatch")
    host_identities: list[dict[str, Any]] = []
    for row in rows:
        prefix = str(row.get("model_key"))
        expected_weight_contract = MODEL_WEIGHT_CONTRACT.get(prefix)
        if expected_weight_contract is None:
            errors.append(f"{prefix}_unknown_model_key")
            continue
        if row.get("model_id") != expected_weight_contract["model_id"]:
            errors.append(f"{prefix}_model_id_mismatch")
        if row.get("revision") != expected_weight_contract["revision"]:
            errors.append(f"{prefix}_revision_mismatch")
        host_identity = row.get("host_identity")
        if not isinstance(host_identity, dict):
            errors.append(f"{prefix}_host_identity_missing")
            host_identity = {}
        else:
            host_identities.append(host_identity)
        for identity_field in (
            "hostname",
            "hardware_model",
            "physical_memory_bytes",
            "python_version",
            "torch_version",
            "transformers_version",
            "device",
            "dtype",
        ):
            if host_identity.get(identity_field) in {None, ""}:
                errors.append(f"{prefix}_host_identity_field_missing:{identity_field}")
        if host_identity.get("device") != "mps" or host_identity.get("dtype") != "float16":
            errors.append(f"{prefix}_host_device_or_dtype_mismatch")
        if row.get("physical_memory_bytes") != host_identity.get("physical_memory_bytes"):
            errors.append(f"{prefix}_physical_memory_identity_mismatch")
        try:
            preload_available = _validate_finite_nonnegative_int(
                row.get("preload_available_memory_bytes"), field="preload_available"
            )
            after_load_available = _validate_finite_nonnegative_int(
                row.get("after_load_available_memory_bytes"), field="after_load_available"
            )
            post_available = _validate_finite_nonnegative_int(
                row.get("post_child_available_memory_bytes"), field="post_available"
            )
            preload_swap = _validate_finite_nonnegative_int(
                row.get("preload_swap_used_bytes"), field="preload_swap"
            )
            after_load_swap = _validate_finite_nonnegative_int(
                row.get("after_load_swap_used_bytes"), field="after_load_swap"
            )
            post_swap = _validate_finite_nonnegative_int(
                row.get("post_child_swap_used_bytes"), field="post_swap"
            )
            _validate_finite_nonnegative_int(row.get("peak_child_rss_bytes"), field="peak_rss")
        except ValueError as exc:
            errors.append(f"{prefix}_receipt_numeric_error:{exc}")
            continue
        if row.get("weight_receipt") != {
            key: expected_weight_contract[key]
            for key in (
                "selected_format",
                "selected_weight_files",
                "selected_weight_bytes",
                "physical_memory_screen_minimum_bytes",
            )
        }:
            errors.append(f"{prefix}_weight_receipt_mismatch")
        conditions = {
            "physical_memory_screen": row.get("physical_memory_bytes", 0)
            >= row.get("weight_receipt", {}).get("physical_memory_screen_minimum_bytes", math.inf),
            "preload_available_floor": preload_available >= 8 * GIB,
            "baseline_swap_zero": preload_swap == 0,
            "runtime_available_floor": after_load_available >= 8 * GIB,
            "swap_delta_zero": after_load_swap <= preload_swap and post_swap <= preload_swap,
            "child_exit": row.get("child_exitcode") == 0,
            "post_child_recovery": post_available >= math.floor(0.9 * preload_available),
            "model_load_completed": row.get("model_load_completed") is True,
            "forward_pass_count_zero": row.get("forward_pass_count") == 0,
        }
        if row.get("gate_conditions") != conditions:
            errors.append(f"{prefix}_gate_conditions_mismatch")
        if row.get("load_calibration_passed") is not all(conditions.values()):
            errors.append(f"{prefix}_load_calibration_decision_mismatch")
    if host_identities and any(identity != host_identities[0] for identity in host_identities[1:]):
        errors.append("load_calibration_host_identity_drift_between_models")
    all_passed = (
        len(rows) == 2
        and all(row.get("load_calibration_passed") is True for row in rows)
    )
    if receipt.get("all_models_passed") is not all_passed:
        errors.append("load_calibration_overall_decision_mismatch")
    if outcome_status == "PASS" and not all_passed:
        errors.append("load_calibration_pass_outcome_without_all_models")
    if outcome_status == "FAIL_OPERATIONAL":
        if all_passed:
            errors.append("load_calibration_failure_outcome_with_all_models")
        if not isinstance(receipt.get("failure_code"), str) or not receipt["failure_code"]:
            errors.append("load_calibration_failure_code_missing")
        if not isinstance(receipt.get("failure_stage"), str) or not receipt["failure_stage"]:
            errors.append("load_calibration_failure_stage_missing")
    for key, expected in {
        "prompt_accessed": False,
        "model_inference_used": False,
        "activation_or_logits_generated": False,
        "scientific_one_shot_consumed": False,
        "capacity_one_shot_authorized": False,
        "stage2g_role_reopened": False,
        "scientific_claim_ready": False,
        "automatic_retry_authorized": False,
    }.items():
        if receipt.get(key) is not expected:
            errors.append(f"load_calibration_boundary_mismatch:{key}")
    return {
        "schema_version": LOAD_CALIBRATION_VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "all_models_passed": all_passed,
        "capacity_one_shot_authorized": False,
        "scientific_claim_ready": False,
    }


def validate_load_calibration_package(
    package_dir: Path, *, repo_root: Path
) -> dict[str, Any]:
    errors: list[str] = []
    declared = package_dir.expanduser()
    directory = declared.resolve()
    try:
        from neural_geometry.artifact_io import assert_path_outside_repo

        assert_path_outside_repo(directory, repo_root.resolve())
    except RuntimeError:
        errors.append("load_calibration_package_must_be_outside_repo")
    if declared.is_symlink() or not directory.is_dir():
        errors.append("load_calibration_package_missing_or_symlinked")
    elif any(path.is_symlink() for path in directory.rglob("*")):
        errors.append("load_calibration_package_contains_symlink")
    files = (
        {path.name for path in directory.iterdir() if path.is_file()}
        if directory.is_dir()
        else set()
    )
    if files != LOAD_CALIBRATION_PACKAGE_FILES:
        errors.append("load_calibration_package_file_set_mismatch")
    receipt: dict[str, Any] = {}
    manifest: dict[str, Any] = {}
    if not errors:
        try:
            receipt = load_json_object(directory / LOAD_CALIBRATION_FILENAME)
            manifest = load_json_object(directory / LOAD_CALIBRATION_MANIFEST_FILENAME)
        except (OSError, ValueError, json.JSONDecodeError) as exc:
            errors.append(f"load_calibration_package_load_error:{type(exc).__name__}")
    if receipt:
        errors.extend(validate_load_calibration_receipt(receipt)["errors"])
    if manifest:
        receipt_path = directory / LOAD_CALIBRATION_FILENAME
        expected_manifest = {
            "schema_version": LOAD_CALIBRATION_MANIFEST_SCHEMA_VERSION,
            "resource_amendment_id": AMENDMENT_ID,
            "resource_amendment_sha256": AMENDMENT_CANONICAL_SHA256,
            "exact_file_set": sorted(LOAD_CALIBRATION_PACKAGE_FILES),
            "receipt": {
                "path": LOAD_CALIBRATION_FILENAME,
                "sha256": _sha256_file(receipt_path),
                "size_bytes": receipt_path.stat().st_size,
            },
            "model_inference_used": False,
            "capacity_one_shot_authorized": False,
            "scientific_claim_ready": False,
        }
        if manifest != expected_manifest:
            errors.append("load_calibration_manifest_mismatch")
    return {
        "schema_version": LOAD_CALIBRATION_VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "all_models_passed": bool(receipt) and receipt.get("all_models_passed") is True,
        "package_dir": str(directory),
        "capacity_one_shot_authorized": False,
        "scientific_claim_ready": False,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate the payload-free capacity-jump resource-readiness amendment."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--amendment", type=Path, default=AMENDMENT_PATH)
    args = parser.parse_args(argv)
    root = args.repo_root.resolve()
    try:
        report = validate_resource_readiness_amendment(
            load_json_object(root / args.amendment),
            analysis_contract=load_json_object(root / ANALYSIS_CONTRACT_PATH),
            preregistration=load_json_object(root / PREREGISTRATION_PATH),
            model_registry=load_json_object(root / MODEL_REGISTRY_PATH),
        )
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as exc:
        report = {
            "schema_version": VALIDATION_SCHEMA_VERSION,
            "valid": False,
            "errors": [f"resource_amendment_validation_error:{type(exc).__name__}:{exc}"],
            "model_cache_read": False,
            "hardware_memory_read": False,
            "model_loaded": False,
            "model_inference_used": False,
            "capacity_one_shot_authorized": False,
            "stage2g_role_reopened": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(report)


if __name__ == "__main__":
    main()
