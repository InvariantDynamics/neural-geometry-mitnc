from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Callable

import numpy as np

from neural_geometry.artifact_io import (
    assert_path_outside_repo,
    canonical_json_sha256,
    load_json_object,
    write_json_object,
)
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.reference_capture_sentinels import SENTINEL_PROMPTS
from neural_geometry.reference_capture_remediation import (
    CONTRACT_PATH as REMEDIATION_CONTRACT_PATH,
    FLOAT16_MAXIMUM_FINITE_VALUE,
    REFERENCE_CAPTURE_HIDDEN_SIZE,
    REFERENCE_CAPTURE_LAYER_COUNT,
    REFERENCE_CAPTURE_PROMPT_COUNT,
    build_reference_capture_remediation_contract,
    evaluate_capture_sanity,
    materialize_mps_float16_tensor,
)


SCHEMA_VERSION = "sno.neural_geometry_reference_capture_v2_runner.v1"
VALIDATION_SCHEMA_VERSION = (
    "sno.neural_geometry_reference_capture_v2_runner_validation.v1"
)
CONTRACT_ID = "neural_geometry_reference_capture_v2_runner_v1"
CONTRACT_PATH = Path(
    "protocols/measurement_contracts/"
    "neural_geometry_reference_capture_v2_runner_v1.json"
)
AUTHORIZATION_FLAG = "--authorize-pythia70m-reference-capture-v2"
MODEL_ID = "EleutherAI/pythia-70m-deduped"
MODEL_REVISION = "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c"
SOURCE_WEIGHT_SHA256 = (
    "3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd"
)
LAYER_INDICES = [0, 3, 6]
RUN_ID = "pythia70m-reference-capture-v2-20260807-v1"
REMEDIATION_CONTRACT_CANONICAL_SHA256 = (
    "72c65a59c2d4a00d6770d99b4f1d90207e9536a5628e3305b5732734a9c4bade"
)
RUNTIME_VERSIONS = {
    "python": "3.12.13",
    "numpy": "2.4.5",
    "torch": "2.12.0",
    "transformers": "5.8.1",
}
CAPTURE_SCHEMA_VERSION = (
    "sno.neural_geometry_llama_cpp_tomography_adapter_capture.v1"
)
RECEIPT_SCHEMA_VERSION = "sno.neural_geometry_reference_capture_v2_receipt.v1"
PACKAGE_SCHEMA_VERSION = "sno.neural_geometry_reference_capture_v2_package.v1"

AUTHORITY_FIELDS = (
    "reference_capture_v2_execution_authorized",
    "model_load_or_inference_authorized",
    "stage_b_equivalence_authorized",
    "candidate_recapture_authorized",
    "rpc_listener_or_remote_command_authorized",
    "pythia12b_load_authorized",
    "capacity_jump_execution_authorized",
    "scientific_claim_ready",
)


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _sha256_file(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_reference_capture_v2_authorization(authorized: bool) -> None:
    if authorized is not True:
        raise PermissionError(
            f"reference capture v2 blocked; pass {AUTHORIZATION_FLAG} only under separate one-shot authority"
        )


def build_reference_capture_v2_runner_contract() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "status": "REFERENCE_CAPTURE_V2_RUNNER_READY_EXECUTION_BLOCKED",
        "evidence_class": "REFERENCE_CAPTURE_RUNNER_SOFTWARE_CONFORMANCE",
        "claim_classification": (
            "guarded_runner_not_reference_capture_backend_equivalence_or_scientific_evidence"
        ),
        **{field: False for field in AUTHORITY_FIELDS},
        "bindings": {
            "remediation_contract": {
                "path": str(REMEDIATION_CONTRACT_PATH),
                "canonical_sha256": REMEDIATION_CONTRACT_CANONICAL_SHA256,
            },
            "failed_run_id": "pythia70m-adapter-stage-b-equivalence-20260806-v1",
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "source_weight_sha256": SOURCE_WEIGHT_SHA256,
            "sentinel_prompt_canonical_sha256": canonical_json_sha256(
                SENTINEL_PROMPTS
            ),
            "layer_indices": list(LAYER_INDICES),
            "expected_shape": [
                REFERENCE_CAPTURE_PROMPT_COUNT,
                REFERENCE_CAPTURE_LAYER_COUNT,
                REFERENCE_CAPTURE_HIDDEN_SIZE,
            ],
            "runtime_versions": dict(RUNTIME_VERSIONS),
        },
        "runner": {
            "run_id": RUN_ID,
            "required_authorization_flag": AUTHORIZATION_FLAG,
            "authorization_guard_precedes_path_or_asset_access": True,
            "local_files_only": True,
            "device": "mps",
            "source_dtype": "float16",
            "capture_dtype": "float32_little_endian",
            "attention_implementation": "eager",
            "microbatch_size": 1,
            "forward_pass_count": REFERENCE_CAPTURE_PROMPT_COUNT,
            "use_cache": False,
            "sampling": False,
            "materialization_helper": (
                "neural_geometry.reference_capture_remediation.materialize_mps_float16_tensor"
            ),
            "fused_mps_view_device_and_dtype_conversion_forbidden": True,
            "prepublication_sanity_gate_required": True,
            "output_directory_must_be_absent_and_outside_git": True,
            "atomic_success_or_failure_publication": True,
            "automatic_retry": False,
        },
        "failure_policy": {
            "authorized_failure_receipt_required": True,
            "partial_capture_never_published_as_success": True,
            "failed_v1_capture_rewrite_forbidden": True,
            "same_contract_retry_authorized": False,
        },
        "next_gate": {
            "passing_capture_authorizes_stage_b_equivalence": False,
            "passing_capture_authorizes_candidate_recapture": False,
            "passing_capture_authorizes_rpc": False,
            "passing_capture_authorizes_pythia12b": False,
            "next_eligible_action_after_pass": (
                "separately_authorized_stage_b_evaluation_against_preserved_single_host_capture"
            ),
        },
        "validation_boundary": {
            "synthetic_only": True,
            "model_cache_read": False,
            "model_or_tokenizer_loaded": False,
            "mps_accessed": False,
            "forward_pass_performed": False,
            "passing_validation_authorizes_execution": False,
        },
    }


def _healthy_synthetic_capture() -> np.ndarray:
    prompt = np.arange(REFERENCE_CAPTURE_PROMPT_COUNT, dtype=np.float32)[:, None, None]
    layer = np.arange(REFERENCE_CAPTURE_LAYER_COUNT, dtype=np.float32)[None, :, None]
    hidden = np.arange(REFERENCE_CAPTURE_HIDDEN_SIZE, dtype=np.float32)[None, None, :]
    return (
        np.sin((prompt + 1) * (hidden + 1) * 0.017)
        + np.cos((layer + 1) * (hidden + 1) * 0.011)
        + prompt * 0.03
        + layer * 0.2
    ).astype("<f4")


def build_synthetic_conformance() -> dict[str, Any]:
    healthy = _healthy_synthetic_capture()
    healthy_report = evaluate_capture_sanity(
        healthy,
        expected_prompt_count=REFERENCE_CAPTURE_PROMPT_COUNT,
        expected_layer_count=REFERENCE_CAPTURE_LAYER_COUNT,
        expected_hidden_size=REFERENCE_CAPTURE_HIDDEN_SIZE,
        source_maximum_absolute_value=FLOAT16_MAXIMUM_FINITE_VALUE,
    )
    corrupt = healthy.copy()
    corrupt[1:] = corrupt[0]
    corrupt[:, 1:] = corrupt[:, :1]
    corrupt[0, 0, 0] = np.float32(FLOAT16_MAXIMUM_FINITE_VALUE * 2)
    corrupt_report = evaluate_capture_sanity(
        corrupt,
        expected_prompt_count=REFERENCE_CAPTURE_PROMPT_COUNT,
        expected_layer_count=REFERENCE_CAPTURE_LAYER_COUNT,
        expected_hidden_size=REFERENCE_CAPTURE_HIDDEN_SIZE,
        source_maximum_absolute_value=FLOAT16_MAXIMUM_FINITE_VALUE,
    )
    return {
        "schema_version": "sno.neural_geometry_reference_capture_v2_synthetic_conformance.v1",
        "valid": healthy_report["valid"] is True and corrupt_report["valid"] is False,
        "healthy_capture_accepted": healthy_report["valid"],
        "corrupt_capture_rejected": not corrupt_report["valid"],
        "corrupt_capture_errors": corrupt_report["errors"],
        "model_cache_read": False,
        "model_or_tokenizer_loaded": False,
        "mps_accessed": False,
        "forward_pass_performed": False,
        "scientific_claim_ready": False,
    }


def validate_reference_capture_v2_runner(
    contract: dict[str, Any], *, remediation_contract: dict[str, Any]
) -> dict[str, Any]:
    errors: list[str] = []
    if contract != build_reference_capture_v2_runner_contract():
        errors.append("reference_capture_v2_runner_contract_mismatch")
    if contract.get("schema_version") != SCHEMA_VERSION:
        errors.append("reference_capture_v2_runner_schema_version_mismatch")
    if remediation_contract != build_reference_capture_remediation_contract():
        errors.append("reference_capture_remediation_contract_mismatch")
    if (
        canonical_json_sha256(remediation_contract)
        != REMEDIATION_CONTRACT_CANONICAL_SHA256
    ):
        errors.append("reference_capture_remediation_digest_mismatch")
    for field in AUTHORITY_FIELDS:
        if contract.get(field) is not False:
            errors.append(f"reference_capture_v2_runner_must_not_set:{field}")
    synthetic = build_synthetic_conformance()
    if not synthetic["valid"]:
        errors.append("reference_capture_v2_synthetic_conformance_failed")
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": errors,
        "status": contract.get("status"),
        "contract_canonical_sha256": canonical_json_sha256(contract),
        "synthetic_conformance": synthetic,
        "execution_authorized": False,
        "model_cache_read": False,
        "model_or_tokenizer_loaded": False,
        "mps_accessed": False,
        "forward_pass_performed": False,
        "scientific_claim_ready": False,
    }


def _validate_runtime_versions() -> dict[str, str]:
    observed = {
        "python": platform.python_version(),
        "numpy": importlib.metadata.version("numpy"),
        "torch": importlib.metadata.version("torch"),
        "transformers": importlib.metadata.version("transformers"),
    }
    if observed != RUNTIME_VERSIONS:
        raise ValueError("reference_capture_v2_runtime_version_mismatch")
    return observed


def _validate_model_snapshot(model_snapshot: Path) -> dict[str, Any]:
    if model_snapshot.name != MODEL_REVISION:
        raise ValueError("reference_capture_v2_model_revision_mismatch")
    source_weight = model_snapshot / "model.safetensors"
    if not source_weight.is_file():
        raise ValueError("reference_capture_v2_source_weight_missing")
    digest = _sha256_file(source_weight)
    if digest != SOURCE_WEIGHT_SHA256:
        raise ValueError("reference_capture_v2_source_weight_sha256_mismatch")
    required = (
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    )
    missing = [name for name in required if not (model_snapshot / name).is_file()]
    if missing:
        raise ValueError(f"reference_capture_v2_snapshot_files_missing:{','.join(missing)}")
    return {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "source_weight_sha256": digest,
        "required_files_present": True,
    }


def _capture_worker(
    model_snapshot: Path, progress: dict[str, Any]
) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.backends.mps.is_available():
        raise RuntimeError("reference_capture_v2_mps_not_available")
    tokenizer = AutoTokenizer.from_pretrained(
        str(model_snapshot), local_files_only=True
    )
    progress["tokenizer_loaded"] = True
    model = AutoModelForCausalLM.from_pretrained(
        str(model_snapshot),
        local_files_only=True,
        dtype=torch.float16,
        attn_implementation="eager",
    )
    progress["model_loaded"] = True
    model.to("mps")
    model.eval()
    tokens: list[list[int]] = []
    captured: list[np.ndarray] = []
    started = time.monotonic()
    try:
        with torch.inference_mode():
            for prompt in SENTINEL_PROMPTS:
                encoded = tokenizer(
                    prompt["text_utf8"],
                    add_special_tokens=False,
                    padding=False,
                    truncation=False,
                    return_tensors="pt",
                )
                token_ids = encoded["input_ids"][0].to(torch.int64).tolist()
                if not token_ids:
                    raise ValueError(
                        f"reference_capture_v2_empty_tokens:{prompt['sentinel_id']}"
                    )
                model_inputs = {key: value.to("mps") for key, value in encoded.items()}
                outputs = model(
                    **model_inputs,
                    output_hidden_states=True,
                    use_cache=False,
                    return_dict=True,
                )
                progress["forward_pass_count"] += 1
                hidden_states = outputs.hidden_states
                if hidden_states is None or len(hidden_states) != 7:
                    raise ValueError("reference_capture_v2_hidden_state_count_mismatch")
                selected = np.stack(
                    [
                        materialize_mps_float16_tensor(
                            hidden_states[layer][0, -1, :]
                        )
                        for layer in LAYER_INDICES
                    ],
                    axis=0,
                ).astype("<f4", copy=False)
                if selected.shape != (
                    REFERENCE_CAPTURE_LAYER_COUNT,
                    REFERENCE_CAPTURE_HIDDEN_SIZE,
                ):
                    raise ValueError("reference_capture_v2_selected_shape_mismatch")
                tokens.append([int(token) for token in token_ids])
                captured.append(selected)
                del outputs, hidden_states, model_inputs
    finally:
        model.to("cpu")
        del model
        gc.collect()
        torch.mps.empty_cache()
    return {
        "tokens": tokens,
        "hidden": np.stack(captured, axis=0).astype("<f4", copy=False),
        "elapsed_seconds": time.monotonic() - started,
    }


def _token_rows(tokens: list[list[int]]) -> tuple[list[dict[str, Any]], list[int]]:
    rows: list[dict[str, Any]] = []
    flattened: list[int] = []
    for prompt, token_ids in zip(SENTINEL_PROMPTS, tokens, strict=True):
        rows.append(
            {
                "sentinel_id": prompt["sentinel_id"],
                "offset": len(flattened),
                "length": len(token_ids),
            }
        )
        flattened.extend(token_ids)
    return rows, flattened


def _write_package_manifest(
    staging: Path, *, status: str, capture_sanity: dict[str, Any] | None
) -> dict[str, Any]:
    filenames = sorted(
        item.name for item in staging.iterdir() if item.is_file() and item.name != "manifest.json"
    )
    manifest = {
        "schema_version": PACKAGE_SCHEMA_VERSION,
        "run_id": RUN_ID,
        "status": status,
        "files": [
            {
                "path": filename,
                "sha256": _sha256_file(staging / filename),
                "size_bytes": (staging / filename).stat().st_size,
            }
            for filename in filenames
        ],
        "capture_sanity": capture_sanity,
        "atomic_publish": True,
        "automatic_retry_authorized": False,
        "stage_b_equivalence_authorized": False,
        "scientific_claim_ready": False,
    }
    write_json_object(staging / "manifest.json", manifest)
    return manifest


def validate_reference_capture_v2_package(package_dir: Path) -> dict[str, Any]:
    errors: list[str] = []
    package_dir = package_dir.expanduser().resolve()
    manifest_path = package_dir / "manifest.json"
    if not manifest_path.is_file():
        return {
            "valid": False,
            "errors": ["reference_capture_v2_manifest_missing"],
            "scientific_claim_ready": False,
        }
    manifest = load_json_object(manifest_path)
    rows = manifest.get("files")
    if not isinstance(rows, list):
        rows = []
        errors.append("reference_capture_v2_manifest_files_invalid")
    listed: list[str] = []
    for row in rows:
        if not isinstance(row, dict) or not isinstance(row.get("path"), str):
            errors.append("reference_capture_v2_manifest_file_row_invalid")
            continue
        filename = row["path"]
        listed.append(filename)
        file_path = package_dir / filename
        if not file_path.is_file():
            errors.append(f"reference_capture_v2_file_missing:{filename}")
            continue
        if row.get("sha256") != _sha256_file(file_path):
            errors.append(f"reference_capture_v2_file_sha256_mismatch:{filename}")
        if row.get("size_bytes") != file_path.stat().st_size:
            errors.append(f"reference_capture_v2_file_size_mismatch:{filename}")
    if len(listed) != len(set(listed)):
        errors.append("reference_capture_v2_manifest_duplicate_files")
    actual = sorted(
        item.name
        for item in package_dir.iterdir()
        if item.is_file() and item.name != "manifest.json"
    )
    if sorted(listed) != actual:
        errors.append("reference_capture_v2_manifest_exact_file_set_mismatch")

    status = manifest.get("status")
    if status == "PASS_REFERENCE_CAPTURE_V2_SANITY":
        expected = {
            "adapter_capture_manifest.json",
            "hidden_states.f32le",
            "reference_capture_v2_receipt.json",
            "token_ids.i32le",
        }
        if set(actual) != expected:
            errors.append("reference_capture_v2_success_file_set_mismatch")
        else:
            adapter = load_json_object(package_dir / "adapter_capture_manifest.json")
            receipt = load_json_object(package_dir / "reference_capture_v2_receipt.json")
            shape = adapter.get("hidden_state_file", {}).get("shape")
            if shape != [
                REFERENCE_CAPTURE_PROMPT_COUNT,
                REFERENCE_CAPTURE_LAYER_COUNT,
                REFERENCE_CAPTURE_HIDDEN_SIZE,
            ]:
                errors.append("reference_capture_v2_success_shape_mismatch")
            else:
                hidden = np.fromfile(package_dir / "hidden_states.f32le", dtype="<f4")
                if hidden.size != int(np.prod(shape)):
                    errors.append("reference_capture_v2_hidden_byte_size_mismatch")
                else:
                    sanity = evaluate_capture_sanity(
                        hidden.reshape(shape),
                        expected_prompt_count=REFERENCE_CAPTURE_PROMPT_COUNT,
                        expected_layer_count=REFERENCE_CAPTURE_LAYER_COUNT,
                        expected_hidden_size=REFERENCE_CAPTURE_HIDDEN_SIZE,
                        source_maximum_absolute_value=FLOAT16_MAXIMUM_FINITE_VALUE,
                    )
                    if sanity["valid"] is not True:
                        errors.append("reference_capture_v2_success_sanity_failed")
                    if manifest.get("capture_sanity") != sanity:
                        errors.append("reference_capture_v2_manifest_sanity_mismatch")
                    if receipt.get("capture_sanity") != sanity:
                        errors.append("reference_capture_v2_receipt_sanity_mismatch")
            if receipt.get("outcome_status") != status:
                errors.append("reference_capture_v2_receipt_status_mismatch")
            if receipt.get("forward_pass_count") != REFERENCE_CAPTURE_PROMPT_COUNT:
                errors.append("reference_capture_v2_forward_pass_count_mismatch")
    elif status == "FAIL_REFERENCE_CAPTURE_V2_OPERATIONAL":
        if "reference_capture_v2_failure.json" not in actual:
            errors.append("reference_capture_v2_failure_receipt_missing")
        if "reference_capture_v2_receipt.json" in actual:
            errors.append("reference_capture_v2_failure_contains_success_receipt")
        if (package_dir / "reference_capture_v2_failure.json").is_file():
            failure = load_json_object(package_dir / "reference_capture_v2_failure.json")
            if failure.get("outcome_status") != status:
                errors.append("reference_capture_v2_failure_status_mismatch")
            if failure.get("same_contract_retry_authorized") is not False:
                errors.append("reference_capture_v2_failure_retry_authority_mismatch")
        if manifest.get("capture_sanity") is not None:
            errors.append("reference_capture_v2_failure_manifest_sanity_must_be_null")
    else:
        errors.append("reference_capture_v2_manifest_status_invalid")
    if manifest.get("automatic_retry_authorized") is not False:
        errors.append("reference_capture_v2_manifest_retry_authority_mismatch")
    if manifest.get("scientific_claim_ready") is not False:
        errors.append("reference_capture_v2_manifest_scientific_claim_mismatch")
    return {
        "schema_version": "sno.neural_geometry_reference_capture_v2_package_validation.v1",
        "valid": not errors,
        "errors": errors,
        "status": status,
        "scientific_claim_ready": False,
    }


def write_reference_capture_v2_package(
    *,
    repo_root: Path,
    model_snapshot: Path,
    output_dir: Path,
    authorized: bool,
    asset_validator: Callable[[Path], dict[str, Any]] = _validate_model_snapshot,
    capture_worker: Callable[[Path, dict[str, Any]], dict[str, Any]] = _capture_worker,
) -> Path:
    # This guard must remain before path resolution, probing, or output creation.
    require_reference_capture_v2_authorization(authorized)
    repo_root = repo_root.expanduser().resolve()
    model_snapshot = model_snapshot.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    assert_path_outside_repo(output_dir, repo_root)
    if output_dir.exists():
        raise FileExistsError("refusing to overwrite reference capture v2 package")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.staging-", dir=output_dir.parent)
    )
    progress: dict[str, Any] = {
        "tokenizer_loaded": False,
        "model_loaded": False,
        "forward_pass_count": 0,
    }
    started_utc = _utc_now()
    stage = "runtime_and_asset_validation"
    try:
        runtime = _validate_runtime_versions()
        asset_receipt = asset_validator(model_snapshot)
        stage = "reference_forward_and_materialization"
        capture = capture_worker(model_snapshot, progress)
        tokens = capture["tokens"]
        hidden = np.asarray(capture["hidden"], dtype="<f4")
        if len(tokens) != REFERENCE_CAPTURE_PROMPT_COUNT:
            raise ValueError("reference_capture_v2_token_row_count_mismatch")
        sanity = evaluate_capture_sanity(
            hidden,
            expected_prompt_count=REFERENCE_CAPTURE_PROMPT_COUNT,
            expected_layer_count=REFERENCE_CAPTURE_LAYER_COUNT,
            expected_hidden_size=REFERENCE_CAPTURE_HIDDEN_SIZE,
            source_maximum_absolute_value=FLOAT16_MAXIMUM_FINITE_VALUE,
        )
        if sanity["valid"] is not True:
            raise ValueError(
                f"reference_capture_v2_sanity_failed:{','.join(sanity['errors'])}"
            )
        stage = "package_publication"
        token_rows, flattened_tokens = _token_rows(tokens)
        np.asarray(flattened_tokens, dtype="<i4").tofile(
            staging / "token_ids.i32le"
        )
        hidden.tofile(staging / "hidden_states.f32le")
        adapter_manifest = {
            "schema_version": CAPTURE_SCHEMA_VERSION,
            "producer": "transformers_mps_reference",
            "producer_version": "v2_staged_cpu_then_float32_owned_copy",
            "backend_mode": "mps_eager",
            "run_id": RUN_ID,
            **asset_receipt,
            "sentinel_prompt_canonical_sha256": canonical_json_sha256(
                SENTINEL_PROMPTS
            ),
            "raw_prompt_text_persisted": False,
            "authorized_capture": True,
            "token_file": {"path": "token_ids.i32le", "dtype": "<i4"},
            "hidden_state_file": {
                "path": "hidden_states.f32le",
                "dtype": "<f4",
                "shape": list(hidden.shape),
                "axis_order": ["prompt", "layer", "hidden_dimension"],
            },
            "layer_indices": list(LAYER_INDICES),
            "tensor_names": [
                "transformers.hidden_states[0]",
                "transformers.hidden_states[3]",
                "transformers.hidden_states[6]",
            ],
            "token_rows": token_rows,
            "runtime": {
                **runtime,
                "device": "mps",
                "torch_dtype": "float16",
                "attention_implementation": "eager",
                "eval_mode": True,
                "microbatch_size": 1,
                "use_cache": False,
                "sampling": False,
                "materialization": "staged_cpu_then_float32_owned_numpy_copy",
            },
        }
        write_json_object(staging / "adapter_capture_manifest.json", adapter_manifest)
        receipt = {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "run_id": RUN_ID,
            "outcome_status": "PASS_REFERENCE_CAPTURE_V2_SANITY",
            "started_utc": started_utc,
            "ended_utc": _utc_now(),
            "elapsed_seconds": float(capture.get("elapsed_seconds", 0.0)),
            **progress,
            "capture_sanity": sanity,
            "automatic_retry_authorized": False,
            "stage_b_equivalence_authorized": False,
            "candidate_recapture_authorized": False,
            "rpc_authorized": False,
            "pythia12b_load_authorized": False,
            "scientific_claim_ready": False,
        }
        write_json_object(staging / "reference_capture_v2_receipt.json", receipt)
        _write_package_manifest(
            staging,
            status="PASS_REFERENCE_CAPTURE_V2_SANITY",
            capture_sanity=sanity,
        )
        package_validation = validate_reference_capture_v2_package(staging)
        if package_validation["valid"] is not True:
            raise ValueError("reference_capture_v2_success_package_validation_failed")
        os.replace(staging, output_dir)
        return output_dir
    except Exception as exc:  # noqa: BLE001 - preserve a bounded one-shot failure receipt
        success_receipt = staging / "reference_capture_v2_receipt.json"
        if success_receipt.exists():
            success_receipt.unlink()
        failure = {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "run_id": RUN_ID,
            "outcome_status": "FAIL_REFERENCE_CAPTURE_V2_OPERATIONAL",
            "failure_stage": stage,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "started_utc": started_utc,
            "ended_utc": _utc_now(),
            **progress,
            "automatic_retry_authorized": False,
            "same_contract_retry_authorized": False,
            "stage_b_equivalence_authorized": False,
            "candidate_recapture_authorized": False,
            "rpc_authorized": False,
            "pythia12b_load_authorized": False,
            "scientific_claim_ready": False,
        }
        write_json_object(staging / "reference_capture_v2_failure.json", failure)
        _write_package_manifest(
            staging,
            status="FAIL_REFERENCE_CAPTURE_V2_OPERATIONAL",
            capture_sanity=None,
        )
        package_validation = validate_reference_capture_v2_package(staging)
        if package_validation["valid"] is not True:
            raise RuntimeError("reference_capture_v2_failure_package_validation_failed")
        os.replace(staging, output_dir)
        return output_dir
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def validate_main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate the payload-free Pythia-70M reference capture v2 runner."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()
    report = validate_reference_capture_v2_runner(
        load_json_object(repo_root / CONTRACT_PATH),
        remediation_contract=load_json_object(repo_root / REMEDIATION_CONTRACT_PATH),
    )
    emit_validation_result(report)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the separately authorized Pythia-70M reference capture v2."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--model-snapshot", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(AUTHORIZATION_FLAG, action="store_true")
    args = parser.parse_args()
    package = write_reference_capture_v2_package(
        repo_root=args.repo_root,
        model_snapshot=args.model_snapshot,
        output_dir=args.output_dir,
        authorized=args.authorize_pythia70m_reference_capture_v2,
    )
    print(json.dumps(load_json_object(package / "manifest.json"), sort_keys=True))


if __name__ == "__main__":
    validate_main()
