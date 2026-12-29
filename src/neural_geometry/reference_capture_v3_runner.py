from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
import platform
import shutil
import stat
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
from neural_geometry.reference_capture_v2_runner import (
    LAYER_INDICES,
    MODEL_ID,
    MODEL_REVISION,
    RUNTIME_VERSIONS,
    SOURCE_WEIGHT_SHA256,
)
from neural_geometry.reference_capture_v3_contract import (
    AUTHORITY_FIELDS as CONTRACT_AUTHORITY_FIELDS,
    CONTRACT_PATH,
    EXPECTED_SHAPE,
    SENTINEL_PROMPT_CANONICAL_SHA256,
    adjudicate_reference_capture_v3_gates,
    build_reference_capture_v3_contract,
)


RUNNER_SCHEMA_VERSION = "sno.neural_geometry_reference_capture_v3_runner.v1"
VALIDATION_SCHEMA_VERSION = (
    "sno.neural_geometry_reference_capture_v3_runner_validation.v1"
)
ATTEMPT_SCHEMA_VERSION = "sno.neural_geometry_reference_capture_v3_attempt.v1"
CAPTURE_SCHEMA_VERSION = (
    "sno.neural_geometry_llama_cpp_tomography_adapter_capture.v1"
)
RECEIPT_SCHEMA_VERSION = "sno.neural_geometry_reference_capture_v3_receipt.v1"
PACKAGE_SCHEMA_VERSION = "sno.neural_geometry_reference_capture_v3_package.v1"
PACKAGE_VALIDATION_SCHEMA_VERSION = (
    "sno.neural_geometry_reference_capture_v3_package_validation.v1"
)
RUN_ID = "pythia70m-reference-capture-v3-20260809-v1"
AUTHORIZATION_FLAG = "--authorize-pythia70m-reference-capture-v3-v1"
V3_CONTRACT_CANONICAL_SHA256 = (
    "b7cfebadd60efa8bf8ed42ed16127f043f0cc4ba47c0e4eede31595e5dbf58d6"
)
FLOAT16_MAXIMUM_FINITE_VALUE = float(np.finfo(np.float16).max)
LIVE_EXECUTION_PROVENANCE = "live_default_callbacks"
SYNTHETIC_EXECUTION_PROVENANCE = "synthetic_injected_callbacks"
LIVE_EVIDENCE_CLASS = "REFERENCE_CAPTURE_V3_ONE_SHOT_RESULT"
SYNTHETIC_EVIDENCE_CLASS = "SYNTHETIC_REFERENCE_CAPTURE_V3_TEST_ONLY"

SUCCESS_FILES = {
    "reference_capture_v3_attempt.json",
    "adapter_capture_manifest.json",
    "token_ids.i32le",
    "source_hidden_states.f16le",
    "hidden_states.f32le",
    "reference_capture_v3_receipt.json",
    "manifest.json",
}
FAILURE_FILES = {
    "reference_capture_v3_attempt.json",
    "reference_capture_v3_failure.json",
    "manifest.json",
}
DOWNSTREAM_AUTHORITY_FIELDS = (
    "automatic_retry_authorized",
    "same_contract_retry_authorized",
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


def _downstream_authority_fields() -> dict[str, bool]:
    return {field: False for field in DOWNSTREAM_AUTHORITY_FIELDS}


def _execution_provenance_fields(*, synthetic_test_package: bool) -> dict[str, Any]:
    return {
        "execution_provenance": (
            SYNTHETIC_EXECUTION_PROVENANCE
            if synthetic_test_package
            else LIVE_EXECUTION_PROVENANCE
        ),
        "evidence_class": (
            SYNTHETIC_EVIDENCE_CLASS
            if synthetic_test_package
            else LIVE_EVIDENCE_CLASS
        ),
        "synthetic_test_package": synthetic_test_package,
        "live_one_shot_result": not synthetic_test_package,
    }


def require_reference_capture_v3_authorization(authorized: bool) -> None:
    if authorized is not True:
        raise PermissionError(
            "reference capture v3 blocked; pass "
            f"{AUTHORIZATION_FLAG} only under separate one-shot authority"
        )


def _healthy_synthetic_witness() -> np.ndarray:
    prompt = np.arange(EXPECTED_SHAPE[0], dtype=np.float32)[:, None, None]
    layer = np.arange(EXPECTED_SHAPE[1], dtype=np.float32)[None, :, None]
    hidden = np.arange(EXPECTED_SHAPE[2], dtype=np.float32)[None, None, :]
    values = (
        np.sin((prompt + 1) * (hidden + 1) * 0.017)
        + np.cos((layer + 1) * (hidden + 1) * 0.011)
        + prompt * 0.03
        + layer * 0.2
    )
    return values.astype("<f2")


def _synthetic_source_summaries(source_f16: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for prompt_index, prompt in enumerate(SENTINEL_PROMPTS):
        for layer_offset, layer_index in enumerate(LAYER_INDICES):
            values = source_f16[prompt_index, layer_offset]
            rows.append(
                {
                    "sentinel_id": prompt["sentinel_id"],
                    "layer_index": layer_index,
                    "element_count": int(values.size),
                    "finite_count": int(np.isfinite(values).sum()),
                    "nan_count": int(np.isnan(values).sum()),
                    "infinity_count": int(np.isinf(values).sum()),
                    "maximum_absolute_value": float(
                        np.max(np.abs(values.astype(np.float32)))
                    ),
                }
            )
    return rows


def _source_gate(
    source_f16: np.ndarray, source_summaries: list[dict[str, Any]]
) -> tuple[bool, bool, list[str]]:
    errors: list[str] = []
    shape_exact = list(source_f16.shape) == EXPECTED_SHAPE and source_f16.dtype == np.dtype("<f2")
    if not shape_exact:
        errors.append("reference_capture_v3_source_f16_shape_or_dtype_mismatch")
    finite = bool(np.isfinite(source_f16).all()) if shape_exact else False
    if not finite:
        errors.append("reference_capture_v3_source_f16_nonfinite")
    if finite and float(np.max(np.abs(source_f16.astype(np.float32)))) > FLOAT16_MAXIMUM_FINITE_VALUE:
        finite = False
        errors.append("reference_capture_v3_source_f16_range_exceeded")
    expected_summaries = _synthetic_source_summaries(source_f16) if shape_exact else []
    if source_summaries != expected_summaries:
        finite = False
        errors.append("reference_capture_v3_source_summary_mismatch")
    return finite, shape_exact, errors


def _structure_gate(hidden_f32: np.ndarray) -> tuple[bool, bool]:
    if list(hidden_f32.shape) != EXPECTED_SHAPE:
        return False, False
    prompt_rows_unique = len(
        {hidden_f32[index].tobytes() for index in range(EXPECTED_SHAPE[0])}
    ) == EXPECTED_SHAPE[0]
    selected_layers_nonidentical = all(
        len({hidden_f32[prompt_index, layer].tobytes() for layer in range(EXPECTED_SHAPE[1])})
        == EXPECTED_SHAPE[1]
        for prompt_index in range(EXPECTED_SHAPE[0])
    )
    return prompt_rows_unique, selected_layers_nonidentical


def _build_control_report() -> dict[str, Any]:
    healthy = _healthy_synthetic_witness()
    healthy_f32 = healthy.astype("<f4")
    positive = {
        "capture_self_identity": np.array_equal(healthy_f32, healthy_f32.copy()),
        "source_float16_serialized_round_trip_identity": np.array_equal(
            healthy, np.frombuffer(healthy.tobytes(), dtype="<f2").reshape(EXPECTED_SHAPE)
        ),
        "capture_float32_serialized_round_trip_identity": np.array_equal(
            healthy_f32,
            np.frombuffer(healthy_f32.tobytes(), dtype="<f4").reshape(EXPECTED_SHAPE),
        ),
        "float16_to_float32_to_float16_bitwise_identity": np.array_equal(
            healthy.view("<u2"), healthy_f32.astype("<f2").view("<u2")
        ),
    }
    source_nan = healthy.copy()
    source_nan[0, 0, 0] = np.float16(np.nan)
    prompt_clone = healthy_f32.copy()
    prompt_clone[1] = prompt_clone[0]
    layer_clone = healthy_f32.copy()
    layer_clone[0, 1] = layer_clone[0, 0]
    witness_flip = healthy.copy()
    witness_flip.view("<u2")[0, 0, 0] ^= np.uint16(1)
    corrupted_bytes = bytearray(healthy_f32.tobytes())
    corrupted_bytes[0] ^= 1
    negative = {
        "synthetic_source_nan_injection": not bool(np.isfinite(source_nan).all()),
        "synthetic_prompt_row_clone": not _structure_gate(prompt_clone)[0],
        "synthetic_selected_layer_clone": not _structure_gate(layer_clone)[1],
        "synthetic_source_float16_witness_bit_flip": not np.array_equal(
            witness_flip.view("<u2"), healthy_f32.astype("<f2").view("<u2")
        ),
        "synthetic_capture_float32_round_trip_corruption": bytes(corrupted_bytes)
        != healthy_f32.tobytes(),
    }
    return {
        "positive": positive,
        "negative": negative,
        "positive_controls_pass": all(positive.values()),
        "negative_controls_rejected": all(negative.values()),
        "scientific_prompt_or_model_result_used_for_control_design": False,
    }


def evaluate_reference_capture_v3_capture(
    *,
    tokens: list[list[int]],
    source_f16: np.ndarray,
    hidden_f32: np.ndarray,
    source_summaries: list[dict[str, Any]],
    source_serialization_exact: bool = True,
    f32_serialization_exact: bool = True,
) -> dict[str, Any]:
    source_f16 = np.asarray(source_f16)
    hidden_f32 = np.asarray(hidden_f32)
    errors: list[str] = []
    tokenization_valid = len(tokens) == EXPECTED_SHAPE[0] and all(
        isinstance(row, list)
        and bool(row)
        and all(isinstance(token, int) and -(2**31) <= token < 2**31 for token in row)
        for row in tokens
    )
    if not tokenization_valid:
        errors.append("reference_capture_v3_tokenization_contract_mismatch")
    source_finite, source_shape_exact, source_errors = _source_gate(
        source_f16, source_summaries
    )
    errors.extend(source_errors)
    f32_shape_exact = list(hidden_f32.shape) == EXPECTED_SHAPE and hidden_f32.dtype == np.dtype("<f4")
    if not f32_shape_exact:
        errors.append("reference_capture_v3_f32_shape_or_dtype_mismatch")
    f32_finite = bool(np.isfinite(hidden_f32).all()) if f32_shape_exact else False
    if not f32_finite:
        errors.append("reference_capture_v3_f32_nonfinite")
    materialized_from_source = (
        source_shape_exact
        and f32_shape_exact
        and np.array_equal(hidden_f32, source_f16.astype("<f4"))
    )
    bitwise_identity = (
        source_shape_exact
        and f32_shape_exact
        and np.array_equal(source_f16.view("<u2"), hidden_f32.astype("<f2").view("<u2"))
    )
    if not materialized_from_source:
        errors.append("reference_capture_v3_f16_to_f32_value_identity_mismatch")
    if not bitwise_identity:
        errors.append("reference_capture_v3_f16_to_f32_to_f16_bitwise_mismatch")
    prompt_rows_unique, selected_layers_nonidentical = _structure_gate(hidden_f32)
    if not prompt_rows_unique:
        errors.append("reference_capture_v3_prompt_rows_not_unique")
    if not selected_layers_nonidentical:
        errors.append("reference_capture_v3_selected_layers_identical")
    controls = _build_control_report()
    gates = {
        "operational_complete": True,
        "tokenization_contract_valid": tokenization_valid,
        "source_f16_finite": source_finite,
        "source_f16_shape_exact": source_shape_exact,
        "source_f16_witness_serialization_exact": source_serialization_exact,
        "f16_to_f32_to_f16_bitwise_identity": materialized_from_source and bitwise_identity,
        "f32_serialization_round_trip_exact": f32_serialization_exact and f32_finite,
        "prompt_rows_unique": prompt_rows_unique,
        "selected_layers_nonidentical": selected_layers_nonidentical,
        "positive_controls_pass": controls["positive_controls_pass"],
        "negative_controls_rejected": controls["negative_controls_rejected"],
    }
    if not source_serialization_exact:
        errors.append("reference_capture_v3_source_serialization_mismatch")
    if not f32_serialization_exact:
        errors.append("reference_capture_v3_f32_serialization_mismatch")
    outcome = adjudicate_reference_capture_v3_gates(gates)
    return {
        "schema_version": "sno.neural_geometry_reference_capture_v3_gate_report.v1",
        "valid": outcome == "PASS_REFERENCE_CAPTURE_V3_SANITY" and not errors,
        "outcome_status": outcome,
        "errors": errors,
        "gates": gates,
        "controls": controls,
        "source_summary_count": len(source_summaries),
        "scientific_claim_ready": False,
    }


def build_reference_capture_v3_runner_conformance() -> dict[str, Any]:
    witness = _healthy_synthetic_witness()
    report = evaluate_reference_capture_v3_capture(
        tokens=[[100 + index, 200 + index] for index in range(EXPECTED_SHAPE[0])],
        source_f16=witness,
        hidden_f32=witness.astype("<f4"),
        source_summaries=_synthetic_source_summaries(witness),
    )
    return {
        "schema_version": RUNNER_SCHEMA_VERSION,
        "status": "REFERENCE_CAPTURE_V3_RUNNER_READY_EXECUTION_BLOCKED",
        "evidence_class": "REFERENCE_CAPTURE_V3_RUNNER_SOFTWARE_CONFORMANCE",
        "claim_classification": (
            "payload_free_guarded_runner_not_capture_backend_equivalence_or_scientific_evidence"
        ),
        "v3_contract_canonical_sha256": V3_CONTRACT_CANONICAL_SHA256,
        "authorization_flag": AUTHORIZATION_FLAG,
        "authorization_guard_precedes_path_asset_cache_output_or_model_library_access": True,
        "attention_implementation": "sdpa",
        "source_float16_witness_required": True,
        "one_model_load_maximum": True,
        "maximum_forward_pass_count": EXPECTED_SHAPE[0],
        "atomic_success_or_failure_publication": True,
        "success_exact_files": sorted(SUCCESS_FILES),
        "failure_exact_files": sorted(FAILURE_FILES),
        "synthetic_gate_report": report,
        "model_cache_read": False,
        "model_or_tokenizer_loaded": False,
        "model_library_imported": False,
        "mps_accessed": False,
        "forward_pass_performed": False,
        "output_package_written": False,
        "execution_authorized": False,
        "scientific_claim_ready": False,
    }


def validate_reference_capture_v3_runner(contract: dict[str, Any]) -> dict[str, Any]:
    errors: list[str] = []
    if contract != build_reference_capture_v3_contract():
        errors.append("reference_capture_v3_contract_mismatch")
    if canonical_json_sha256(contract) != V3_CONTRACT_CANONICAL_SHA256:
        errors.append("reference_capture_v3_contract_digest_mismatch")
    for field in CONTRACT_AUTHORITY_FIELDS:
        if contract.get(field) is not False:
            errors.append(f"reference_capture_v3_contract_must_not_set:{field}")
    conformance = build_reference_capture_v3_runner_conformance()
    if conformance["synthetic_gate_report"]["valid"] is not True:
        errors.append("reference_capture_v3_runner_synthetic_conformance_failed")
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": errors,
        **conformance,
    }


def _validate_runtime_versions() -> dict[str, str]:
    observed = {
        "python": platform.python_version(),
        "numpy": importlib.metadata.version("numpy"),
        "torch": importlib.metadata.version("torch"),
        "transformers": importlib.metadata.version("transformers"),
    }
    if observed != RUNTIME_VERSIONS:
        raise ValueError("reference_capture_v3_runtime_version_mismatch")
    return observed


def _validate_model_snapshot(model_snapshot: Path) -> dict[str, Any]:
    if model_snapshot.name != MODEL_REVISION:
        raise ValueError("reference_capture_v3_model_revision_mismatch")
    required = (
        "config.json",
        "model.safetensors",
        "tokenizer.json",
        "tokenizer_config.json",
    )
    missing = [name for name in required if not (model_snapshot / name).is_file()]
    if missing:
        raise ValueError(f"reference_capture_v3_snapshot_files_missing:{','.join(missing)}")
    source_weight = model_snapshot / "model.safetensors"
    digest = _sha256_file(source_weight)
    if digest != SOURCE_WEIGHT_SHA256:
        raise ValueError("reference_capture_v3_source_weight_sha256_mismatch")
    return {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "source_weight_sha256": digest,
        "required_files_present": True,
    }


def _capture_worker(model_snapshot: Path, progress: dict[str, Any]) -> dict[str, Any]:
    # Imports intentionally remain behind the explicit one-shot guard and attempt receipt.
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.backends.mps.is_available():
        raise RuntimeError("reference_capture_v3_mps_not_available")
    tokenizer = AutoTokenizer.from_pretrained(str(model_snapshot), local_files_only=True)
    progress["tokenizer_loaded"] = True
    model = AutoModelForCausalLM.from_pretrained(
        str(model_snapshot),
        local_files_only=True,
        dtype=torch.float16,
        attn_implementation="sdpa",
    )
    progress["model_loaded"] = True
    progress["model_load_count"] = 1
    model.to("mps")
    model.eval()
    tokens: list[list[int]] = []
    captured: list[np.ndarray] = []
    source_summaries: list[dict[str, Any]] = []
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
                    raise ValueError(f"reference_capture_v3_empty_tokens:{prompt['sentinel_id']}")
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
                    raise ValueError("reference_capture_v3_hidden_state_count_mismatch")
                selected: list[np.ndarray] = []
                for layer_index in LAYER_INDICES:
                    source = hidden_states[layer_index][0, -1, :].detach()
                    if source.device.type != "mps" or source.dtype != torch.float16:
                        raise ValueError("reference_capture_v3_source_device_or_dtype_mismatch")
                    if tuple(source.shape) != (EXPECTED_SHAPE[2],):
                        raise ValueError("reference_capture_v3_selected_shape_mismatch")
                    finite_mask = torch.isfinite(source)
                    finite_count = int(finite_mask.sum().item())
                    nan_count = int(torch.isnan(source).sum().item())
                    infinity_count = int(torch.isinf(source).sum().item())
                    maximum_absolute_value = float(source.abs().max().item())
                    source_summaries.append(
                        {
                            "sentinel_id": prompt["sentinel_id"],
                            "layer_index": layer_index,
                            "element_count": int(source.numel()),
                            "finite_count": finite_count,
                            "nan_count": nan_count,
                            "infinity_count": infinity_count,
                            "maximum_absolute_value": maximum_absolute_value,
                        }
                    )
                    if finite_count != source.numel() or nan_count or infinity_count:
                        raise FloatingPointError(
                            f"reference_capture_v3_source_nonfinite:{prompt['sentinel_id']}:{layer_index}"
                        )
                    if maximum_absolute_value > FLOAT16_MAXIMUM_FINITE_VALUE:
                        raise FloatingPointError(
                            f"reference_capture_v3_source_range_exceeded:{prompt['sentinel_id']}:{layer_index}"
                        )
                    owned_cpu_f16 = (
                        source.to(device="cpu", dtype=torch.float16)
                        .contiguous()
                        .clone()
                        .numpy()
                        .copy()
                    )
                    selected.append(np.asarray(owned_cpu_f16, dtype="<f2"))
                tokens.append([int(token) for token in token_ids])
                captured.append(np.stack(selected, axis=0).astype("<f2", copy=False))
                del outputs, hidden_states, model_inputs
    finally:
        model.to("cpu")
        del model
        gc.collect()
        torch.mps.empty_cache()
    source_f16 = np.stack(captured, axis=0).astype("<f2", copy=False)
    return {
        "tokens": tokens,
        "source_f16": source_f16,
        "hidden_f32": source_f16.astype("<f4"),
        "source_summaries": source_summaries,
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
    staging: Path, *, status: str, synthetic_test_package: bool
) -> dict[str, Any]:
    filenames = sorted(
        item.name for item in staging.iterdir() if item.is_file() and item.name != "manifest.json"
    )
    manifest = {
        "schema_version": PACKAGE_SCHEMA_VERSION,
        "run_id": RUN_ID,
        "status": status,
        "v3_contract_canonical_sha256": V3_CONTRACT_CANONICAL_SHA256,
        "files": [
            {
                "path": filename,
                "sha256": _sha256_file(staging / filename),
                "size_bytes": (staging / filename).stat().st_size,
            }
            for filename in filenames
        ],
        "atomic_publish": True,
        "one_shot_result_review_required": True,
        **_execution_provenance_fields(
            synthetic_test_package=synthetic_test_package
        ),
        **_downstream_authority_fields(),
    }
    write_json_object(staging / "manifest.json", manifest)
    return manifest


def _contains_raw_prompt_field(value: Any) -> bool:
    if isinstance(value, dict):
        if any(key in {"prompt", "prompt_text", "raw_prompt_text", "text_utf8"} for key in value):
            return True
        return any(_contains_raw_prompt_field(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_raw_prompt_field(item) for item in value)
    return False


def _validate_authority_fields(value: dict[str, Any], errors: list[str], prefix: str) -> None:
    for field in DOWNSTREAM_AUTHORITY_FIELDS:
        if value.get(field) is not False:
            errors.append(f"reference_capture_v3_{prefix}_authority_mismatch:{field}")


def _valid_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _load_package_json(
    path: Path, *, prefix: str, errors: list[str]
) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        errors.append(f"reference_capture_v3_{prefix}_json_invalid")
        return None
    if not isinstance(payload, dict):
        errors.append(f"reference_capture_v3_{prefix}_json_object_invalid")
        return None
    return payload


def _validate_provenance_fields(
    value: dict[str, Any], errors: list[str], prefix: str
) -> bool | None:
    provenance = value.get("execution_provenance")
    if provenance == LIVE_EXECUTION_PROVENANCE:
        synthetic_test_package = False
    elif provenance == SYNTHETIC_EXECUTION_PROVENANCE:
        synthetic_test_package = True
    else:
        errors.append(f"reference_capture_v3_{prefix}_execution_provenance_invalid")
        return None
    expected = _execution_provenance_fields(
        synthetic_test_package=synthetic_test_package
    )
    for field, expected_value in expected.items():
        if value.get(field) != expected_value:
            errors.append(f"reference_capture_v3_{prefix}_provenance_mismatch:{field}")
    return synthetic_test_package


def _validate_artifact_binding(
    value: dict[str, Any],
    *,
    prefix: str,
    schema_version: str,
    synthetic_test_package: bool | None,
    errors: list[str],
) -> None:
    if value.get("schema_version") != schema_version:
        errors.append(f"reference_capture_v3_{prefix}_schema_version_mismatch")
    if value.get("run_id") != RUN_ID:
        errors.append(f"reference_capture_v3_{prefix}_run_id_mismatch")
    if value.get("v3_contract_canonical_sha256") != V3_CONTRACT_CANONICAL_SHA256:
        errors.append(f"reference_capture_v3_{prefix}_contract_digest_mismatch")
    observed_synthetic = _validate_provenance_fields(value, errors, prefix)
    if (
        synthetic_test_package is not None
        and observed_synthetic is not None
        and observed_synthetic != synthetic_test_package
    ):
        errors.append(f"reference_capture_v3_{prefix}_provenance_cross_artifact_mismatch")
    _validate_authority_fields(value, errors, prefix)


def _validate_attempt(
    attempt: dict[str, Any],
    *,
    synthetic_test_package: bool | None,
    errors: list[str],
) -> None:
    _validate_artifact_binding(
        attempt,
        prefix="attempt",
        schema_version=ATTEMPT_SCHEMA_VERSION,
        synthetic_test_package=synthetic_test_package,
        errors=errors,
    )
    for field, expected in (
        ("model_id", MODEL_ID),
        ("model_revision", MODEL_REVISION),
        ("source_weight_sha256", SOURCE_WEIGHT_SHA256),
        ("sentinel_prompt_canonical_sha256", SENTINEL_PROMPT_CANONICAL_SHA256),
    ):
        if attempt.get(field) != expected:
            errors.append(f"reference_capture_v3_attempt_binding_mismatch:{field}")
    if attempt.get("raw_prompt_text_persisted") is not False:
        errors.append("reference_capture_v3_attempt_raw_prompt_policy_mismatch")
    expected_consumed = synthetic_test_package is False
    if attempt.get("one_shot_execution_authority_consumed") is not expected_consumed:
        errors.append("reference_capture_v3_attempt_authority_receipt_mismatch")
    if not isinstance(attempt.get("started_utc"), str) or not attempt["started_utc"]:
        errors.append("reference_capture_v3_attempt_started_utc_invalid")


def _mapping_field(
    value: dict[str, Any], field: str, *, prefix: str, errors: list[str]
) -> dict[str, Any] | None:
    nested = value.get(field)
    if not isinstance(nested, dict):
        errors.append(f"reference_capture_v3_{prefix}_{field}_invalid")
        return None
    return nested


def _package_validation_result(
    errors: list[str],
    *,
    status: Any = None,
    declared_synthetic: bool | None = None,
) -> dict[str, Any]:
    valid = not errors
    return {
        "schema_version": PACKAGE_VALIDATION_SCHEMA_VERSION,
        "valid": valid,
        "errors": errors,
        "status": status,
        "declared_synthetic_test_package": declared_synthetic,
        "synthetic_test_package": valid and declared_synthetic is True,
        "live_one_shot_result": valid and declared_synthetic is False,
        "scientific_claim_ready": False,
    }


def _path_has_symlink_component(path: Path) -> bool:
    absolute = Path(os.path.abspath(path))
    for component in reversed((absolute, *absolute.parents)):
        try:
            if component.is_symlink():
                return True
        except OSError:
            return True
    return False


def validate_reference_capture_v3_package(package_dir: Path) -> dict[str, Any]:
    errors: list[str] = []
    package_dir = package_dir.expanduser()
    if _path_has_symlink_component(package_dir):
        return _package_validation_result(
            ["reference_capture_v3_package_path_symlink_forbidden"]
        )
    if not package_dir.is_dir():
        return _package_validation_result(
            ["reference_capture_v3_package_directory_missing"]
        )
    try:
        entries = list(package_dir.iterdir())
    except OSError:
        return _package_validation_result(
            ["reference_capture_v3_package_directory_unreadable"]
        )
    actual = {item.name for item in entries}
    safe_regular_files: set[str] = set()
    for item in entries:
        try:
            item_stat = item.lstat()
        except OSError:
            errors.append(f"reference_capture_v3_package_entry_unreadable:{item.name}")
            continue
        if item.is_symlink():
            errors.append(f"reference_capture_v3_package_symlink_forbidden:{item.name}")
        elif stat.S_ISREG(item_stat.st_mode):
            safe_regular_files.add(item.name)
        else:
            errors.append(f"reference_capture_v3_package_entry_not_regular:{item.name}")
    manifest_path = package_dir / "manifest.json"
    if "manifest.json" not in safe_regular_files:
        errors.append("reference_capture_v3_manifest_missing_or_unsafe")
        return _package_validation_result(errors)
    manifest = _load_package_json(manifest_path, prefix="manifest", errors=errors)
    if manifest is None:
        return _package_validation_result(errors)
    rows = manifest.get("files")
    if not isinstance(rows, list):
        rows = []
        errors.append("reference_capture_v3_manifest_files_invalid")
    listed: list[str] = []
    for row in rows:
        if not isinstance(row, dict):
            errors.append("reference_capture_v3_manifest_file_row_invalid")
            continue
        if set(row) != {"path", "sha256", "size_bytes"}:
            errors.append("reference_capture_v3_manifest_file_row_fields_mismatch")
        filename = row.get("path")
        if (
            not isinstance(filename, str)
            or not filename
            or filename in {".", "..", "manifest.json"}
            or "/" in filename
            or "\\" in filename
            or Path(filename).name != filename
        ):
            errors.append("reference_capture_v3_manifest_file_path_invalid")
            continue
        listed.append(filename)
        if not _valid_sha256(row.get("sha256")):
            errors.append(f"reference_capture_v3_manifest_file_sha256_invalid:{filename}")
        size_bytes = row.get("size_bytes")
        if (
            not isinstance(size_bytes, int)
            or isinstance(size_bytes, bool)
            or size_bytes < 0
        ):
            errors.append(f"reference_capture_v3_manifest_file_size_invalid:{filename}")
        file_path = package_dir / filename
        if filename not in safe_regular_files:
            errors.append(f"reference_capture_v3_file_missing:{filename}")
            continue
        try:
            observed_sha256 = _sha256_file(file_path)
            observed_size = file_path.stat().st_size
        except OSError:
            errors.append(f"reference_capture_v3_file_unreadable:{filename}")
            continue
        if row.get("sha256") != observed_sha256:
            errors.append(f"reference_capture_v3_file_sha256_mismatch:{filename}")
        if row.get("size_bytes") != observed_size:
            errors.append(f"reference_capture_v3_file_size_mismatch:{filename}")
    if len(listed) != len(set(listed)):
        errors.append("reference_capture_v3_manifest_duplicate_files")
    if set(listed) != actual - {"manifest.json"}:
        errors.append("reference_capture_v3_manifest_exact_file_set_mismatch")
    if manifest.get("schema_version") != PACKAGE_SCHEMA_VERSION:
        errors.append("reference_capture_v3_manifest_schema_version_mismatch")
    if manifest.get("run_id") != RUN_ID:
        errors.append("reference_capture_v3_manifest_run_id_mismatch")
    if manifest.get("v3_contract_canonical_sha256") != V3_CONTRACT_CANONICAL_SHA256:
        errors.append("reference_capture_v3_manifest_contract_digest_mismatch")
    if manifest.get("atomic_publish") is not True:
        errors.append("reference_capture_v3_manifest_atomic_publish_mismatch")
    if manifest.get("one_shot_result_review_required") is not True:
        errors.append("reference_capture_v3_manifest_review_requirement_mismatch")
    synthetic_test_package = _validate_provenance_fields(manifest, errors, "manifest")
    _validate_authority_fields(manifest, errors, "manifest")

    status = manifest.get("status")
    if not isinstance(status, str):
        errors.append("reference_capture_v3_manifest_status_invalid")
        return _package_validation_result(
            errors,
            status=status,
            declared_synthetic=synthetic_test_package,
        )
    if status == "PASS_REFERENCE_CAPTURE_V3_SANITY":
        if actual != SUCCESS_FILES:
            errors.append("reference_capture_v3_success_file_set_mismatch")
        elif SUCCESS_FILES <= safe_regular_files:
            attempt = _load_package_json(
                package_dir / "reference_capture_v3_attempt.json",
                prefix="attempt",
                errors=errors,
            )
            adapter = _load_package_json(
                package_dir / "adapter_capture_manifest.json",
                prefix="adapter",
                errors=errors,
            )
            receipt = _load_package_json(
                package_dir / "reference_capture_v3_receipt.json",
                prefix="receipt",
                errors=errors,
            )
            if attempt is None or adapter is None or receipt is None:
                return _package_validation_result(
                    errors,
                    status=status,
                    declared_synthetic=synthetic_test_package,
                )
            for name, value in (("attempt", attempt), ("adapter", adapter), ("receipt", receipt)):
                if _contains_raw_prompt_field(value):
                    errors.append(f"reference_capture_v3_raw_prompt_field_forbidden:{name}")
            _validate_attempt(
                attempt,
                synthetic_test_package=synthetic_test_package,
                errors=errors,
            )
            _validate_artifact_binding(
                adapter,
                prefix="adapter",
                schema_version=CAPTURE_SCHEMA_VERSION,
                synthetic_test_package=synthetic_test_package,
                errors=errors,
            )
            _validate_artifact_binding(
                receipt,
                prefix="receipt",
                schema_version=RECEIPT_SCHEMA_VERSION,
                synthetic_test_package=synthetic_test_package,
                errors=errors,
            )
            for field, expected in (
                ("model_id", MODEL_ID),
                ("model_revision", MODEL_REVISION),
                ("source_weight_sha256", SOURCE_WEIGHT_SHA256),
                ("sentinel_prompt_canonical_sha256", SENTINEL_PROMPT_CANONICAL_SHA256),
            ):
                if adapter.get(field) != expected:
                    errors.append(f"reference_capture_v3_adapter_binding_mismatch:{field}")
            if adapter.get("required_files_present") is not True:
                errors.append("reference_capture_v3_adapter_asset_receipt_mismatch")
            if adapter.get("raw_prompt_text_persisted") is not False:
                errors.append("reference_capture_v3_adapter_raw_prompt_policy_mismatch")
            if adapter.get("attention_implementation") != "sdpa":
                errors.append("reference_capture_v3_adapter_attention_mismatch")
            expected_producer = (
                "synthetic_injected_test_callbacks"
                if synthetic_test_package is True
                else "transformers_mps_reference"
            )
            expected_backend = (
                "synthetic_test" if synthetic_test_package is True else "mps_sdpa"
            )
            expected_asset_provenance = (
                "injected_test_callback"
                if synthetic_test_package is True
                else "default_model_snapshot_validator"
            )
            if adapter.get("producer") != expected_producer:
                errors.append("reference_capture_v3_adapter_producer_mismatch")
            if adapter.get("backend_mode") != expected_backend:
                errors.append("reference_capture_v3_adapter_backend_mode_mismatch")
            if adapter.get("asset_validation_provenance") != expected_asset_provenance:
                errors.append("reference_capture_v3_adapter_asset_provenance_mismatch")
            source_file = _mapping_field(
                adapter,
                "source_hidden_state_file",
                prefix="adapter",
                errors=errors,
            )
            hidden_file = _mapping_field(
                adapter, "hidden_state_file", prefix="adapter", errors=errors
            )
            token_file = _mapping_field(
                adapter, "token_file", prefix="adapter", errors=errors
            )
            if source_file is not None and source_file != {
                "path": "source_hidden_states.f16le",
                "dtype": "<f2",
                "shape": list(EXPECTED_SHAPE),
                "axis_order": ["prompt", "layer", "hidden_dimension"],
            }:
                errors.append("reference_capture_v3_source_file_manifest_mismatch")
            if hidden_file is not None and hidden_file != {
                "path": "hidden_states.f32le",
                "dtype": "<f4",
                "shape": list(EXPECTED_SHAPE),
                "axis_order": ["prompt", "layer", "hidden_dimension"],
            }:
                errors.append("reference_capture_v3_f32_file_manifest_mismatch")
            if token_file is not None and token_file != {
                "path": "token_ids.i32le",
                "dtype": "<i4",
            }:
                errors.append("reference_capture_v3_token_file_manifest_mismatch")
            if adapter.get("layer_indices") != list(LAYER_INDICES):
                errors.append("reference_capture_v3_layer_indices_mismatch")
            runtime = _mapping_field(
                adapter, "runtime", prefix="adapter", errors=errors
            )
            if runtime is not None:
                for field, expected in RUNTIME_VERSIONS.items():
                    if runtime.get(field) != expected:
                        errors.append(f"reference_capture_v3_runtime_binding_mismatch:{field}")
                expected_device = (
                    "synthetic_test_callback"
                    if synthetic_test_package is True
                    else "mps"
                )
                for field, expected in (
                    ("device", expected_device),
                    ("torch_dtype", "float16"),
                    ("attention_implementation", "sdpa"),
                    ("eval_mode", True),
                    ("microbatch_size", 1),
                    ("use_cache", False),
                    ("sampling", False),
                    (
                        "materialization",
                        "owned_contiguous_cpu_f16_then_little_endian_f32",
                    ),
                ):
                    if runtime.get(field) != expected:
                        errors.append(f"reference_capture_v3_runtime_binding_mismatch:{field}")
            source = np.fromfile(package_dir / "source_hidden_states.f16le", dtype="<f2")
            hidden = np.fromfile(package_dir / "hidden_states.f32le", dtype="<f4")
            expected_elements = int(np.prod(EXPECTED_SHAPE))
            if source.size != expected_elements:
                errors.append("reference_capture_v3_source_byte_size_mismatch")
            if hidden.size != expected_elements:
                errors.append("reference_capture_v3_f32_byte_size_mismatch")
            token_rows = adapter.get("token_rows")
            tokens: list[list[int]] = []
            if not isinstance(token_rows, list) or len(token_rows) != EXPECTED_SHAPE[0]:
                errors.append("reference_capture_v3_token_rows_mismatch")
            else:
                flat_tokens = np.fromfile(package_dir / "token_ids.i32le", dtype="<i4")
                cursor = 0
                for prompt, row in zip(SENTINEL_PROMPTS, token_rows, strict=True):
                    if (
                        not isinstance(row, dict)
                        or set(row) != {"sentinel_id", "offset", "length"}
                        or row.get("sentinel_id") != prompt["sentinel_id"]
                        or row.get("offset") != cursor
                        or not isinstance(row.get("length"), int)
                        or isinstance(row.get("length"), bool)
                        or row["length"] <= 0
                        or cursor + row["length"] > flat_tokens.size
                    ):
                        errors.append("reference_capture_v3_token_row_coverage_mismatch")
                        break
                    tokens.append([int(value) for value in flat_tokens[cursor : cursor + row["length"]]])
                    cursor += row["length"]
                if cursor != flat_tokens.size:
                    errors.append("reference_capture_v3_token_file_coverage_mismatch")
            if source.size == expected_elements and hidden.size == expected_elements and len(tokens) == EXPECTED_SHAPE[0]:
                source = source.reshape(EXPECTED_SHAPE)
                hidden = hidden.reshape(EXPECTED_SHAPE)
                gate_report = evaluate_reference_capture_v3_capture(
                    tokens=tokens,
                    source_f16=source,
                    hidden_f32=hidden,
                    source_summaries=(
                        receipt["source_summaries"]
                        if isinstance(receipt.get("source_summaries"), list)
                        else []
                    ),
                    source_serialization_exact=np.array_equal(
                        source, np.frombuffer(source.tobytes(), dtype="<f2").reshape(EXPECTED_SHAPE)
                    ),
                    f32_serialization_exact=np.array_equal(
                        hidden, np.frombuffer(hidden.tobytes(), dtype="<f4").reshape(EXPECTED_SHAPE)
                    ),
                )
                if gate_report["valid"] is not True:
                    errors.append("reference_capture_v3_success_gate_validation_failed")
                if receipt.get("gate_report") != gate_report:
                    errors.append("reference_capture_v3_receipt_gate_report_mismatch")
            if not isinstance(receipt.get("source_summaries"), list):
                errors.append("reference_capture_v3_receipt_source_summaries_invalid")
            if receipt.get("outcome_status") != status:
                errors.append("reference_capture_v3_receipt_status_mismatch")
            if receipt.get("model_load_count") != 1:
                errors.append("reference_capture_v3_model_load_count_mismatch")
            if receipt.get("forward_pass_count") != EXPECTED_SHAPE[0]:
                errors.append("reference_capture_v3_forward_pass_count_mismatch")
            if receipt.get("one_shot_result_review_required") is not True:
                errors.append("reference_capture_v3_receipt_review_requirement_mismatch")
            if receipt.get("started_utc") != attempt.get("started_utc"):
                errors.append("reference_capture_v3_started_utc_mismatch")
            if not isinstance(receipt.get("ended_utc"), str) or not receipt["ended_utc"]:
                errors.append("reference_capture_v3_receipt_ended_utc_invalid")
    elif status in {
        "FAIL_REFERENCE_CAPTURE_V3_OPERATIONAL",
        "FAIL_REFERENCE_CAPTURE_V3_TOKENIZATION_CONTRACT",
        "FAIL_REFERENCE_CAPTURE_V3_SOURCE_NUMERICS",
        "FAIL_REFERENCE_CAPTURE_V3_MATERIALIZATION_IDENTITY",
        "FAIL_REFERENCE_CAPTURE_V3_STRUCTURE_SANITY",
        "FAIL_REFERENCE_CAPTURE_V3_CONTROL_SENSITIVITY",
    }:
        if actual != FAILURE_FILES:
            errors.append("reference_capture_v3_failure_file_set_mismatch")
        elif FAILURE_FILES <= safe_regular_files:
            attempt = _load_package_json(
                package_dir / "reference_capture_v3_attempt.json",
                prefix="attempt",
                errors=errors,
            )
            failure = _load_package_json(
                package_dir / "reference_capture_v3_failure.json",
                prefix="failure",
                errors=errors,
            )
            if attempt is None or failure is None:
                return _package_validation_result(
                    errors,
                    status=status,
                    declared_synthetic=synthetic_test_package,
                )
            if _contains_raw_prompt_field(attempt) or _contains_raw_prompt_field(failure):
                errors.append("reference_capture_v3_failure_raw_prompt_field_forbidden")
            _validate_attempt(
                attempt,
                synthetic_test_package=synthetic_test_package,
                errors=errors,
            )
            _validate_artifact_binding(
                failure,
                prefix="failure",
                schema_version=RECEIPT_SCHEMA_VERSION,
                synthetic_test_package=synthetic_test_package,
                errors=errors,
            )
            if failure.get("outcome_status") != status:
                errors.append("reference_capture_v3_failure_status_mismatch")
            failure_stage = failure.get("failure_stage")
            if not isinstance(failure_stage, str) or failure_stage not in {
                "runtime_and_asset_validation",
                "reference_forward_and_source_materialization",
                "prepublication_gate_evaluation",
                "package_materialization",
            }:
                errors.append("reference_capture_v3_failure_stage_missing")
            if not isinstance(failure.get("error_type"), str) or not failure["error_type"]:
                errors.append("reference_capture_v3_failure_error_type_invalid")
            if not _valid_sha256(failure.get("error_detail_sha256")):
                errors.append("reference_capture_v3_failure_error_digest_invalid")
            if failure.get("one_shot_result_review_required") is not True:
                errors.append("reference_capture_v3_failure_review_requirement_mismatch")
            if failure.get("started_utc") != attempt.get("started_utc"):
                errors.append("reference_capture_v3_started_utc_mismatch")
            if not isinstance(failure.get("ended_utc"), str) or not failure["ended_utc"]:
                errors.append("reference_capture_v3_failure_ended_utc_invalid")
            for field, maximum in (
                ("model_load_count", 1),
                ("forward_pass_count", EXPECTED_SHAPE[0]),
            ):
                observed = failure.get(field)
                if (
                    not isinstance(observed, int)
                    or isinstance(observed, bool)
                    or not 0 <= observed <= maximum
                ):
                    errors.append(f"reference_capture_v3_failure_{field}_invalid")
    else:
        errors.append("reference_capture_v3_manifest_status_invalid")
    return _package_validation_result(
        errors,
        status=status,
        declared_synthetic=synthetic_test_package,
    )


def _clear_staging_except_attempt(staging: Path) -> None:
    for item in staging.iterdir():
        if item.name != "reference_capture_v3_attempt.json":
            if item.is_dir():
                shutil.rmtree(item)
            else:
                item.unlink()


def write_reference_capture_v3_package(
    *,
    repo_root: Path,
    model_snapshot: Path,
    output_dir: Path,
    authorized: bool,
    asset_validator: Callable[[Path], dict[str, Any]] = _validate_model_snapshot,
    capture_worker: Callable[[Path, dict[str, Any]], dict[str, Any]] = _capture_worker,
) -> Path:
    # This guard must remain before path expansion/resolution, asset or cache probing,
    # output creation, runtime validation, and Torch/Transformers import.
    require_reference_capture_v3_authorization(authorized)
    synthetic_test_package = (
        asset_validator is not _validate_model_snapshot
        or capture_worker is not _capture_worker
    )
    repo_root = repo_root.expanduser().resolve()
    model_snapshot = model_snapshot.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    assert_path_outside_repo(output_dir, repo_root)
    if output_dir.exists():
        raise FileExistsError("refusing to overwrite reference capture v3 package")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.staging-", dir=output_dir.parent))
    started_utc = _utc_now()
    progress: dict[str, Any] = {
        "tokenizer_loaded": False,
        "model_loaded": False,
        "model_load_count": 0,
        "forward_pass_count": 0,
    }
    attempt = {
        "schema_version": ATTEMPT_SCHEMA_VERSION,
        "run_id": RUN_ID,
        "started_utc": started_utc,
        "v3_contract_canonical_sha256": V3_CONTRACT_CANONICAL_SHA256,
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "source_weight_sha256": SOURCE_WEIGHT_SHA256,
        "sentinel_prompt_canonical_sha256": SENTINEL_PROMPT_CANONICAL_SHA256,
        "raw_prompt_text_persisted": False,
        "one_shot_execution_authority_consumed": not synthetic_test_package,
        **_execution_provenance_fields(
            synthetic_test_package=synthetic_test_package
        ),
        **_downstream_authority_fields(),
    }
    stage = "runtime_and_asset_validation"
    outcome_status = "FAIL_REFERENCE_CAPTURE_V3_OPERATIONAL"
    try:
        runtime = _validate_runtime_versions()
        asset_receipt = asset_validator(model_snapshot)
        write_json_object(staging / "reference_capture_v3_attempt.json", attempt)
        stage = "reference_forward_and_source_materialization"
        capture = capture_worker(model_snapshot, progress)
        tokens = capture["tokens"]
        source_f16 = np.asarray(capture["source_f16"])
        hidden_f32 = np.asarray(capture["hidden_f32"])
        source_summaries = capture["source_summaries"]
        stage = "prepublication_gate_evaluation"
        gate_report = evaluate_reference_capture_v3_capture(
            tokens=tokens,
            source_f16=source_f16,
            hidden_f32=hidden_f32,
            source_summaries=source_summaries,
        )
        outcome_status = gate_report["outcome_status"]
        if gate_report["valid"] is not True:
            raise ValueError(f"reference_capture_v3_gate_failed:{outcome_status}")
        stage = "package_materialization"
        token_rows, flattened_tokens = _token_rows(tokens)
        np.asarray(flattened_tokens, dtype="<i4").tofile(staging / "token_ids.i32le")
        source_f16.astype("<f2", copy=False).tofile(staging / "source_hidden_states.f16le")
        hidden_f32.astype("<f4", copy=False).tofile(staging / "hidden_states.f32le")
        source_round_trip = np.fromfile(staging / "source_hidden_states.f16le", dtype="<f2").reshape(EXPECTED_SHAPE)
        f32_round_trip = np.fromfile(staging / "hidden_states.f32le", dtype="<f4").reshape(EXPECTED_SHAPE)
        gate_report = evaluate_reference_capture_v3_capture(
            tokens=tokens,
            source_f16=source_round_trip,
            hidden_f32=f32_round_trip,
            source_summaries=source_summaries,
            source_serialization_exact=np.array_equal(source_f16, source_round_trip),
            f32_serialization_exact=np.array_equal(hidden_f32, f32_round_trip),
        )
        outcome_status = gate_report["outcome_status"]
        if gate_report["valid"] is not True:
            raise ValueError(f"reference_capture_v3_serialization_gate_failed:{outcome_status}")
        adapter_manifest = {
            "schema_version": CAPTURE_SCHEMA_VERSION,
            "producer": (
                "synthetic_injected_test_callbacks"
                if synthetic_test_package
                else "transformers_mps_reference"
            ),
            "producer_version": "v3_source_f16_witness_then_owned_f32",
            "backend_mode": "synthetic_test" if synthetic_test_package else "mps_sdpa",
            "attention_implementation": "sdpa",
            "run_id": RUN_ID,
            "v3_contract_canonical_sha256": V3_CONTRACT_CANONICAL_SHA256,
            "asset_validation_provenance": (
                "injected_test_callback"
                if synthetic_test_package
                else "default_model_snapshot_validator"
            ),
            **asset_receipt,
            "sentinel_prompt_canonical_sha256": SENTINEL_PROMPT_CANONICAL_SHA256,
            "raw_prompt_text_persisted": False,
            "token_file": {"path": "token_ids.i32le", "dtype": "<i4"},
            "source_hidden_state_file": {
                "path": "source_hidden_states.f16le",
                "dtype": "<f2",
                "shape": list(EXPECTED_SHAPE),
                "axis_order": ["prompt", "layer", "hidden_dimension"],
            },
            "hidden_state_file": {
                "path": "hidden_states.f32le",
                "dtype": "<f4",
                "shape": list(EXPECTED_SHAPE),
                "axis_order": ["prompt", "layer", "hidden_dimension"],
            },
            "layer_indices": list(LAYER_INDICES),
            "token_rows": token_rows,
            "runtime": {
                **runtime,
                "device": (
                    "synthetic_test_callback" if synthetic_test_package else "mps"
                ),
                "torch_dtype": "float16",
                "attention_implementation": "sdpa",
                "eval_mode": True,
                "microbatch_size": 1,
                "use_cache": False,
                "sampling": False,
                "materialization": "owned_contiguous_cpu_f16_then_little_endian_f32",
            },
            **_execution_provenance_fields(
                synthetic_test_package=synthetic_test_package
            ),
            **_downstream_authority_fields(),
        }
        write_json_object(staging / "adapter_capture_manifest.json", adapter_manifest)
        receipt = {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "run_id": RUN_ID,
            "v3_contract_canonical_sha256": V3_CONTRACT_CANONICAL_SHA256,
            "outcome_status": outcome_status,
            "started_utc": started_utc,
            "ended_utc": _utc_now(),
            "elapsed_seconds": float(capture.get("elapsed_seconds", 0.0)),
            **progress,
            "source_summaries": source_summaries,
            "gate_report": gate_report,
            "one_shot_result_review_required": True,
            **_execution_provenance_fields(
                synthetic_test_package=synthetic_test_package
            ),
            **_downstream_authority_fields(),
        }
        write_json_object(staging / "reference_capture_v3_receipt.json", receipt)
        _write_package_manifest(
            staging,
            status=outcome_status,
            synthetic_test_package=synthetic_test_package,
        )
        package_validation = validate_reference_capture_v3_package(staging)
        if package_validation["valid"] is not True:
            raise ValueError(
                "reference_capture_v3_success_package_validation_failed:"
                + ",".join(package_validation["errors"])
            )
        os.replace(staging, output_dir)
        return output_dir
    except Exception as exc:  # noqa: BLE001 - preserve bounded one-shot evidence
        if not outcome_status.startswith("FAIL_REFERENCE_CAPTURE_V3_"):
            outcome_status = "FAIL_REFERENCE_CAPTURE_V3_OPERATIONAL"
        attempt_path = staging / "reference_capture_v3_attempt.json"
        if not attempt_path.is_file():
            write_json_object(attempt_path, attempt)
        _clear_staging_except_attempt(staging)
        failure = {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "run_id": RUN_ID,
            "v3_contract_canonical_sha256": V3_CONTRACT_CANONICAL_SHA256,
            "outcome_status": outcome_status,
            "failure_stage": stage,
            "error_type": type(exc).__name__,
            "error_detail_sha256": hashlib.sha256(str(exc).encode("utf-8")).hexdigest(),
            "started_utc": started_utc,
            "ended_utc": _utc_now(),
            **progress,
            "one_shot_result_review_required": True,
            **_execution_provenance_fields(
                synthetic_test_package=synthetic_test_package
            ),
            **_downstream_authority_fields(),
        }
        write_json_object(staging / "reference_capture_v3_failure.json", failure)
        _write_package_manifest(
            staging,
            status=outcome_status,
            synthetic_test_package=synthetic_test_package,
        )
        package_validation = validate_reference_capture_v3_package(staging)
        if package_validation["valid"] is not True:
            raise RuntimeError(
                "reference_capture_v3_failure_package_validation_failed:"
                + ",".join(package_validation["errors"])
            ) from exc
        os.replace(staging, output_dir)
        return output_dir
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def validate_main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate the payload-free Pythia-70M reference capture v3 runner."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()
    emit_validation_result(
        validate_reference_capture_v3_runner(load_json_object(repo_root / CONTRACT_PATH))
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the separately authorized one-shot Pythia-70M reference capture v3."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--model-snapshot", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(AUTHORIZATION_FLAG, action="store_true")
    args = parser.parse_args()
    package = write_reference_capture_v3_package(
        repo_root=args.repo_root,
        model_snapshot=args.model_snapshot,
        output_dir=args.output_dir,
        authorized=args.authorize_pythia70m_reference_capture_v3_v1,
    )
    print(json.dumps(load_json_object(package / "manifest.json"), sort_keys=True))


if __name__ == "__main__":
    validate_main()
