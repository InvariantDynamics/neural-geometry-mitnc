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

from neural_geometry.artifact_io import (
    assert_path_outside_repo,
    canonical_json_sha256,
    load_json_object,
    write_json_object,
)
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.reference_capture_sentinels import SENTINEL_PROMPTS
from neural_geometry.reference_capture_v2_failure_review import (
    CONTRACT_PATH as FAILURE_REVIEW_CONTRACT_PATH,
    build_reference_capture_v2_failure_review,
)
from neural_geometry.reference_capture_v2_runner import (
    MODEL_ID,
    MODEL_REVISION,
    RUNTIME_VERSIONS,
    SOURCE_WEIGHT_SHA256,
)


SCHEMA_VERSION = "sno.neural_geometry_pythia70m_finiteness_canary_runner.v1"
VALIDATION_SCHEMA_VERSION = (
    "sno.neural_geometry_pythia70m_finiteness_canary_runner_validation.v1"
)
RECEIPT_SCHEMA_VERSION = "sno.neural_geometry_pythia70m_finiteness_canary_receipt.v1"
PACKAGE_SCHEMA_VERSION = "sno.neural_geometry_pythia70m_finiteness_canary_package.v1"
CONTRACT_ID = "neural_geometry_pythia70m_finiteness_canary_runner_v1"
CONTRACT_PATH = Path(
    "protocols/measurement_contracts/"
    "neural_geometry_pythia70m_finiteness_canary_runner_v1.json"
)
AUTHORIZATION_FLAG = "--authorize-pythia70m-attention-path-finiteness-canary-v1"
RUN_ID = "pythia70m-attention-path-finiteness-canary-v1"
FAILURE_REVIEW_CONTRACT_CANONICAL_SHA256 = (
    "c73711d7d485103d4cf526b62d59b3d57646c9c2dee4471777cd6274e7cba4cb"
)
PUBLIC_SENTINEL = dict(SENTINEL_PROMPTS[0])
PUBLIC_SENTINEL_CANONICAL_SHA256 = canonical_json_sha256(PUBLIC_SENTINEL)
EXPECTED_HIDDEN_STATE_COUNT = 7
MAXIMUM_FORWARD_PASS_COUNT = 3

ARMS: tuple[dict[str, Any], ...] = (
    {
        "arm_id": "cpu_float32_eager_control",
        "device": "cpu",
        "dtype": "float32",
        "attention_implementation": "eager",
        "use_cache": False,
    },
    {
        "arm_id": "mps_float16_sdpa",
        "device": "mps",
        "dtype": "float16",
        "attention_implementation": "sdpa",
        "use_cache": False,
    },
    {
        "arm_id": "mps_float16_eager",
        "device": "mps",
        "dtype": "float16",
        "attention_implementation": "eager",
        "use_cache": False,
    },
)

AUTHORITY_FIELDS = (
    "canary_execution_authorized",
    "reference_recapture_authorized",
    "stage_b_equivalence_authorized",
    "candidate_recapture_authorized",
    "rpc_listener_or_remote_command_authorized",
    "pythia12b_load_authorized",
    "capacity_jump_execution_authorized",
    "scientific_claim_ready",
)

CANARY_STATUSES = {
    "CANARY_EAGER_PATH_DIFFERENTIAL_OBSERVED",
    "CANARY_MPS_FLOAT16_SHARED_NONFINITE",
    "CANARY_SDPA_SPECIFIC_OR_ORDERING_ANOMALY",
    "CANARY_ALL_ARMS_FINITE_FULL_RUN_INTERACTION_UNRESOLVED",
    "CANARY_CPU_CONTROL_INVALID",
    "FAIL_CANARY_OPERATIONAL",
}


def _utc_now() -> str:
    return datetime.now(UTC).isoformat().replace("+00:00", "Z")


def _sha256_file(file_path: Path) -> str:
    digest = hashlib.sha256()
    with file_path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_canary_authorization(authorized: bool) -> None:
    if authorized is not True:
        raise PermissionError(
            f"Pythia-70M finiteness canary blocked; pass {AUTHORIZATION_FLAG} only under separate one-shot authority"
        )


def build_finiteness_canary_runner_contract() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "status": "PYTHIA70M_FINITENESS_CANARY_RUNNER_READY_EXECUTION_BLOCKED",
        "evidence_class": "MODEL_FINITENESS_CANARY_RUNNER_SOFTWARE_CONFORMANCE",
        "claim_classification": (
            "guarded_canary_runner_not_reference_backend_equivalence_or_scientific_evidence"
        ),
        **{field: False for field in AUTHORITY_FIELDS},
        "bindings": {
            "failure_review_contract": {
                "path": str(FAILURE_REVIEW_CONTRACT_PATH),
                "canonical_sha256": FAILURE_REVIEW_CONTRACT_CANONICAL_SHA256,
            },
            "failed_v2_run_id": "pythia70m-reference-capture-v2-20260807-v1",
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "source_weight_sha256": SOURCE_WEIGHT_SHA256,
            "public_sentinel_id": PUBLIC_SENTINEL["sentinel_id"],
            "public_sentinel_canonical_sha256": PUBLIC_SENTINEL_CANONICAL_SHA256,
            "runtime_versions": dict(RUNTIME_VERSIONS),
        },
        "hypothesis": {
            "candidate": (
                "eager attention is a necessary contributor to the observed nonfinite MPS float16 reference output"
            ),
            "supporting_pattern": (
                "CPU eager finite, MPS SDPA finite, and MPS eager nonfinite"
            ),
            "falsifiers": [
                "MPS SDPA is also nonfinite",
                "MPS eager is finite",
                "the CPU float32 eager control is nonfinite or operationally invalid",
            ],
        },
        "runner": {
            "run_id": RUN_ID,
            "required_authorization_flag": AUTHORIZATION_FLAG,
            "authorization_guard_precedes_path_or_asset_access": True,
            "local_files_only": True,
            "public_sentinel_count": 1,
            "microbatch_size": 1,
            "use_cache": False,
            "sampling": False,
            "expected_hidden_state_count": EXPECTED_HIDDEN_STATE_COUNT,
            "maximum_forward_pass_count": MAXIMUM_FORWARD_PASS_COUNT,
            "ordered_arms": [dict(arm) for arm in ARMS],
            "continue_to_distinct_arms_after_arm_failure": True,
            "continuation_is_not_retry": True,
            "automatic_retry": False,
            "output_directory_must_be_absent_and_outside_git": True,
            "atomic_metadata_only_publication": True,
        },
        "artifact_policy": {
            "raw_prompt_text_persisted": False,
            "token_ids_persisted": False,
            "logits_persisted": False,
            "hidden_states_persisted": False,
            "raw_tensor_values_persisted": False,
            "allowed_output": (
                "token_count_and_digest_plus_per_layer_and_logits_finiteness_range_counts"
            ),
        },
        "decision_table": {
            "cpu_finite_sdpa_finite_eager_nonfinite": (
                "CANARY_EAGER_PATH_DIFFERENTIAL_OBSERVED"
            ),
            "cpu_finite_sdpa_nonfinite_eager_nonfinite": (
                "CANARY_MPS_FLOAT16_SHARED_NONFINITE"
            ),
            "cpu_finite_sdpa_nonfinite_eager_finite": (
                "CANARY_SDPA_SPECIFIC_OR_ORDERING_ANOMALY"
            ),
            "cpu_finite_sdpa_finite_eager_finite": (
                "CANARY_ALL_ARMS_FINITE_FULL_RUN_INTERACTION_UNRESOLVED"
            ),
            "cpu_nonfinite": "CANARY_CPU_CONTROL_INVALID",
            "any_arm_operational_failure": "FAIL_CANARY_OPERATIONAL",
        },
        "preservation_and_next_gate": {
            "v1_and_v2_failures_immutable": True,
            "same_contract_retry_authorized": False,
            "candidate_reference_v3_authorized": False,
            "stage_b_equivalence_authorized": False,
            "pythia12b_load_authorized": False,
            "passing_or_discriminating_result_requires_failure_review": True,
            "canary_result_alone_authorizes_no_later_execution": True,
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


def _synthetic_arm(arm_id: str, *, finite: bool) -> dict[str, Any]:
    return {
        "arm_id": arm_id,
        "configuration": dict(next(arm for arm in ARMS if arm["arm_id"] == arm_id)),
        "status": "COMPLETE",
        "model_loaded": True,
        "forward_pass_performed": True,
        "all_observed_tensors_finite": finite,
        "hidden_state_count": EXPECTED_HIDDEN_STATE_COUNT,
        "hidden_state_summaries": [
            {
                "layer_index": index,
                "element_count": 512,
                "finite_count": 512 if finite else 511,
                "nonfinite_count": 0 if finite else 1,
                "nan_count": 0 if finite else 1,
                "positive_infinity_count": 0,
                "negative_infinity_count": 0,
                "finite_minimum": -1.0,
                "finite_maximum": 1.0,
                "finite_maximum_absolute_value": 1.0,
            }
            for index in range(EXPECTED_HIDDEN_STATE_COUNT)
        ],
        "logits_summary": {
            "element_count": 50304,
            "finite_count": 50304 if finite else 50303,
            "nonfinite_count": 0 if finite else 1,
            "nan_count": 0 if finite else 1,
            "positive_infinity_count": 0,
            "negative_infinity_count": 0,
            "finite_minimum": -1.0,
            "finite_maximum": 1.0,
            "finite_maximum_absolute_value": 1.0,
        },
        "elapsed_seconds": 0.01,
    }


def adjudicate_canary(arm_results: list[dict[str, Any]]) -> str:
    if [row.get("arm_id") for row in arm_results] != [arm["arm_id"] for arm in ARMS]:
        return "FAIL_CANARY_OPERATIONAL"
    if any(row.get("status") != "COMPLETE" for row in arm_results):
        return "FAIL_CANARY_OPERATIONAL"
    finite = [row.get("all_observed_tensors_finite") is True for row in arm_results]
    cpu_finite, sdpa_finite, eager_finite = finite
    if not cpu_finite:
        return "CANARY_CPU_CONTROL_INVALID"
    if sdpa_finite and not eager_finite:
        return "CANARY_EAGER_PATH_DIFFERENTIAL_OBSERVED"
    if not sdpa_finite and not eager_finite:
        return "CANARY_MPS_FLOAT16_SHARED_NONFINITE"
    if not sdpa_finite and eager_finite:
        return "CANARY_SDPA_SPECIFIC_OR_ORDERING_ANOMALY"
    return "CANARY_ALL_ARMS_FINITE_FULL_RUN_INTERACTION_UNRESOLVED"


def build_synthetic_conformance() -> dict[str, Any]:
    cases = {
        "eager_specific": [True, True, False],
        "mps_shared": [True, False, False],
        "sdpa_specific": [True, False, True],
        "all_finite": [True, True, True],
        "cpu_invalid": [False, True, False],
    }
    outcomes = {
        name: adjudicate_canary(
            [
                _synthetic_arm(arm["arm_id"], finite=finite)
                for arm, finite in zip(ARMS, pattern, strict=True)
            ]
        )
        for name, pattern in cases.items()
    }
    expected = {
        "eager_specific": "CANARY_EAGER_PATH_DIFFERENTIAL_OBSERVED",
        "mps_shared": "CANARY_MPS_FLOAT16_SHARED_NONFINITE",
        "sdpa_specific": "CANARY_SDPA_SPECIFIC_OR_ORDERING_ANOMALY",
        "all_finite": "CANARY_ALL_ARMS_FINITE_FULL_RUN_INTERACTION_UNRESOLVED",
        "cpu_invalid": "CANARY_CPU_CONTROL_INVALID",
    }
    return {
        "schema_version": "sno.neural_geometry_pythia70m_finiteness_canary_synthetic_conformance.v1",
        "valid": outcomes == expected,
        "outcomes": outcomes,
        "operational_failure_outcome": adjudicate_canary(
            [
                {**_synthetic_arm(arm["arm_id"], finite=True), "status": "ERROR"}
                if index == 1
                else _synthetic_arm(arm["arm_id"], finite=True)
                for index, arm in enumerate(ARMS)
            ]
        ),
        "model_cache_read": False,
        "model_or_tokenizer_loaded": False,
        "mps_accessed": False,
        "forward_pass_performed": False,
        "scientific_claim_ready": False,
    }


def validate_finiteness_canary_runner(
    contract: dict[str, Any], *, failure_review_contract: dict[str, Any]
) -> dict[str, Any]:
    errors: list[str] = []
    if contract != build_finiteness_canary_runner_contract():
        errors.append("finiteness_canary_runner_contract_mismatch")
    if contract.get("schema_version") != SCHEMA_VERSION:
        errors.append("finiteness_canary_runner_schema_version_mismatch")
    if failure_review_contract != build_reference_capture_v2_failure_review():
        errors.append("finiteness_canary_failure_review_contract_mismatch")
    if canonical_json_sha256(failure_review_contract) != FAILURE_REVIEW_CONTRACT_CANONICAL_SHA256:
        errors.append("finiteness_canary_failure_review_digest_mismatch")
    for field in AUTHORITY_FIELDS:
        if contract.get(field) is not False:
            errors.append(f"finiteness_canary_runner_must_not_set:{field}")
    synthetic = build_synthetic_conformance()
    if synthetic["valid"] is not True:
        errors.append("finiteness_canary_synthetic_conformance_failed")
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": errors,
        "status": contract.get("status"),
        "contract_canonical_sha256": canonical_json_sha256(contract),
        "synthetic_conformance": synthetic,
        "canary_execution_authorized": False,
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
        raise ValueError("finiteness_canary_runtime_version_mismatch")
    return observed


def _validate_model_snapshot(model_snapshot: Path) -> dict[str, Any]:
    if model_snapshot.name != MODEL_REVISION:
        raise ValueError("finiteness_canary_model_revision_mismatch")
    source_weight = model_snapshot / "model.safetensors"
    if not source_weight.is_file():
        raise ValueError("finiteness_canary_source_weight_missing")
    digest = _sha256_file(source_weight)
    if digest != SOURCE_WEIGHT_SHA256:
        raise ValueError("finiteness_canary_source_weight_sha256_mismatch")
    for required in ("config.json", "tokenizer.json", "tokenizer_config.json"):
        if not (model_snapshot / required).is_file():
            raise ValueError(f"finiteness_canary_snapshot_file_missing:{required}")
    return {
        "model_id": MODEL_ID,
        "model_revision": MODEL_REVISION,
        "source_weight_sha256": digest,
    }


def _tensor_summary(tensor: Any) -> dict[str, Any]:
    import torch

    source_dtype = str(tensor.dtype).removeprefix("torch.")
    cpu = tensor.detach().cpu()
    finite = torch.isfinite(cpu)
    finite_values = cpu[finite].to(dtype=torch.float64)
    return {
        "source_dtype": source_dtype,
        "shape": list(cpu.shape),
        "element_count": int(cpu.numel()),
        "finite_count": int(finite.sum().item()),
        "nonfinite_count": int((~finite).sum().item()),
        "nan_count": int(torch.isnan(cpu).sum().item()),
        "positive_infinity_count": int(torch.isposinf(cpu).sum().item()),
        "negative_infinity_count": int(torch.isneginf(cpu).sum().item()),
        "finite_minimum": float(finite_values.min().item()) if finite_values.numel() else None,
        "finite_maximum": float(finite_values.max().item()) if finite_values.numel() else None,
        "finite_maximum_absolute_value": (
            float(finite_values.abs().max().item()) if finite_values.numel() else None
        ),
    }


def _canary_worker(model_snapshot: Path, progress: dict[str, Any]) -> dict[str, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.backends.mps.is_available():
        raise RuntimeError("finiteness_canary_mps_not_available")
    tokenizer = AutoTokenizer.from_pretrained(str(model_snapshot), local_files_only=True)
    progress["tokenizer_loaded"] = True
    encoded = tokenizer(
        PUBLIC_SENTINEL["text_utf8"],
        add_special_tokens=False,
        padding=False,
        truncation=False,
        return_tensors="pt",
    )
    token_ids = [int(value) for value in encoded["input_ids"][0].tolist()]
    if not token_ids:
        raise ValueError("finiteness_canary_empty_tokens")
    arm_results: list[dict[str, Any]] = []
    for arm in ARMS:
        started = time.monotonic()
        model: Any | None = None
        row: dict[str, Any] = {
            "arm_id": arm["arm_id"],
            "configuration": dict(arm),
            "status": "ERROR",
            "model_loaded": False,
            "forward_pass_performed": False,
        }
        try:
            dtype = torch.float32 if arm["dtype"] == "float32" else torch.float16
            model = AutoModelForCausalLM.from_pretrained(
                str(model_snapshot),
                local_files_only=True,
                dtype=dtype,
                attn_implementation=arm["attention_implementation"],
            )
            row["model_loaded"] = True
            progress["model_load_count"] += 1
            model.to(arm["device"])
            model.eval()
            model_inputs = {key: value.to(arm["device"]) for key, value in encoded.items()}
            with torch.inference_mode():
                outputs = model(
                    **model_inputs,
                    output_hidden_states=True,
                    use_cache=False,
                    return_dict=True,
                )
            progress["forward_pass_count"] += 1
            row["forward_pass_performed"] = True
            hidden_states = outputs.hidden_states
            if hidden_states is None or len(hidden_states) != EXPECTED_HIDDEN_STATE_COUNT:
                raise ValueError("finiteness_canary_hidden_state_count_mismatch")
            hidden_summaries = [
                {"layer_index": index, **_tensor_summary(value[0, -1, :])}
                for index, value in enumerate(hidden_states)
            ]
            logits_summary = _tensor_summary(outputs.logits[0, -1, :])
            row.update(
                {
                    "status": "COMPLETE",
                    "hidden_state_count": len(hidden_summaries),
                    "hidden_state_summaries": hidden_summaries,
                    "logits_summary": logits_summary,
                    "all_observed_tensors_finite": all(
                        item["nonfinite_count"] == 0 for item in hidden_summaries
                    )
                    and logits_summary["nonfinite_count"] == 0,
                }
            )
        except Exception as exc:  # noqa: BLE001 - preserve each distinct arm outcome
            row["error_type"] = type(exc).__name__
            row["error"] = str(exc)
        finally:
            row["elapsed_seconds"] = time.monotonic() - started
            arm_results.append(row)
            if model is not None:
                model.to("cpu")
                del model
            gc.collect()
            torch.mps.empty_cache()
    del tokenizer
    return {
        "public_sentinel_id": PUBLIC_SENTINEL["sentinel_id"],
        "token_count": len(token_ids),
        "token_ids_canonical_sha256": canonical_json_sha256(token_ids),
        "arm_results": arm_results,
    }


def _write_manifest(staging: Path) -> None:
    receipt = staging / "finiteness_canary_receipt.json"
    write_json_object(
        staging / "manifest.json",
        {
            "schema_version": PACKAGE_SCHEMA_VERSION,
            "run_id": RUN_ID,
            "files": [
                {
                    "path": receipt.name,
                    "sha256": _sha256_file(receipt),
                    "size_bytes": receipt.stat().st_size,
                }
            ],
            "metadata_only": True,
            "raw_payloads_persisted": False,
            "automatic_retry_authorized": False,
            "reference_recapture_authorized": False,
            "stage_b_equivalence_authorized": False,
            "pythia12b_load_authorized": False,
            "scientific_claim_ready": False,
        },
    )


def _contains_forbidden_payload_key(value: Any) -> bool:
    forbidden = {
        "prompt_text",
        "text_utf8",
        "token_ids",
        "hidden_states",
        "logits",
        "tensor_values",
        "raw_values",
    }
    if isinstance(value, dict):
        return any(
            key in forbidden or _contains_forbidden_payload_key(item)
            for key, item in value.items()
        )
    if isinstance(value, list):
        return any(_contains_forbidden_payload_key(item) for item in value)
    return False


def _validate_arm_results(arm_results: Any) -> list[str]:
    errors: list[str] = []
    if not isinstance(arm_results, list) or len(arm_results) != len(ARMS):
        return ["finiteness_canary_arm_results_invalid"]
    for index, (row, expected_arm) in enumerate(zip(arm_results, ARMS, strict=True)):
        prefix = f"finiteness_canary_arm_{index}"
        if not isinstance(row, dict):
            errors.append(f"{prefix}_not_object")
            continue
        if row.get("arm_id") != expected_arm["arm_id"]:
            errors.append(f"{prefix}_identity_mismatch")
        if row.get("configuration") != expected_arm:
            errors.append(f"{prefix}_configuration_mismatch")
        if row.get("status") == "ERROR":
            if not isinstance(row.get("error_type"), str) or not isinstance(row.get("error"), str):
                errors.append(f"{prefix}_error_metadata_missing")
            continue
        if row.get("status") != "COMPLETE":
            errors.append(f"{prefix}_status_invalid")
            continue
        summaries = row.get("hidden_state_summaries")
        if not isinstance(summaries, list) or len(summaries) != EXPECTED_HIDDEN_STATE_COUNT:
            errors.append(f"{prefix}_hidden_summaries_invalid")
            continue
        if [item.get("layer_index") for item in summaries if isinstance(item, dict)] != list(
            range(EXPECTED_HIDDEN_STATE_COUNT)
        ):
            errors.append(f"{prefix}_layer_indices_invalid")
        observed_summaries = [*summaries, row.get("logits_summary")]
        computed_all_finite = True
        for summary in observed_summaries:
            if not isinstance(summary, dict):
                errors.append(f"{prefix}_tensor_summary_invalid")
                computed_all_finite = False
                continue
            counts = [
                summary.get("element_count"),
                summary.get("finite_count"),
                summary.get("nonfinite_count"),
                summary.get("nan_count"),
                summary.get("positive_infinity_count"),
                summary.get("negative_infinity_count"),
            ]
            if any(not isinstance(count, int) or count < 0 for count in counts):
                errors.append(f"{prefix}_tensor_counts_invalid")
                computed_all_finite = False
                continue
            element_count, finite_count, nonfinite_count, nan_count, posinf_count, neginf_count = counts
            if finite_count + nonfinite_count != element_count:
                errors.append(f"{prefix}_finite_partition_invalid")
            if nan_count + posinf_count + neginf_count != nonfinite_count:
                errors.append(f"{prefix}_nonfinite_partition_invalid")
            computed_all_finite = computed_all_finite and nonfinite_count == 0
        if row.get("all_observed_tensors_finite") is not computed_all_finite:
            errors.append(f"{prefix}_finiteness_adjudication_mismatch")
    return errors


def validate_finiteness_canary_package(package_dir: Path) -> dict[str, Any]:
    errors: list[str] = []
    package_dir = package_dir.expanduser().resolve()
    manifest_path = package_dir / "manifest.json"
    receipt_path = package_dir / "finiteness_canary_receipt.json"
    if not manifest_path.is_file() or not receipt_path.is_file():
        return {
            "valid": False,
            "errors": ["finiteness_canary_package_files_missing"],
            "scientific_claim_ready": False,
        }
    actual = sorted(item.name for item in package_dir.iterdir() if item.is_file())
    if actual != ["finiteness_canary_receipt.json", "manifest.json"]:
        errors.append("finiteness_canary_package_exact_file_set_mismatch")
    manifest = load_json_object(manifest_path)
    receipt = load_json_object(receipt_path)
    rows = manifest.get("files")
    if not isinstance(rows, list) or len(rows) != 1 or rows[0].get("path") != receipt_path.name:
        errors.append("finiteness_canary_manifest_files_invalid")
    else:
        if rows[0].get("sha256") != _sha256_file(receipt_path):
            errors.append("finiteness_canary_receipt_sha256_mismatch")
        if rows[0].get("size_bytes") != receipt_path.stat().st_size:
            errors.append("finiteness_canary_receipt_size_mismatch")
    status = receipt.get("outcome_status")
    if status not in CANARY_STATUSES:
        errors.append("finiteness_canary_status_invalid")
    for count_field in ("model_load_count", "forward_pass_count"):
        count = receipt.get(count_field, 0)
        if not isinstance(count, int) or count < 0 or count > MAXIMUM_FORWARD_PASS_COUNT:
            errors.append(f"finiteness_canary_{count_field}_limit_exceeded")
    arm_results = receipt.get("arm_results")
    if arm_results is not None:
        errors.extend(_validate_arm_results(arm_results))
        if adjudicate_canary(arm_results) != status:
            errors.append("finiteness_canary_adjudication_mismatch")
    elif status != "FAIL_CANARY_OPERATIONAL":
        errors.append("finiteness_canary_arm_results_missing")
    for field in (
        "automatic_retry_authorized",
        "reference_recapture_authorized",
        "stage_b_equivalence_authorized",
        "pythia12b_load_authorized",
        "scientific_claim_ready",
    ):
        if receipt.get(field) is not False:
            errors.append(f"finiteness_canary_receipt_must_not_set:{field}")
        if manifest.get(field) is not False:
            errors.append(f"finiteness_canary_manifest_must_not_set:{field}")
    for field in (
        "raw_prompt_text_persisted",
        "token_ids_persisted",
        "raw_payloads_persisted",
    ):
        if receipt.get(field) is not False:
            errors.append(f"finiteness_canary_payload_boundary_must_be_false:{field}")
    if _contains_forbidden_payload_key(receipt):
        errors.append("finiteness_canary_forbidden_raw_payload_key")
    if manifest.get("metadata_only") is not True or manifest.get("raw_payloads_persisted") is not False:
        errors.append("finiteness_canary_manifest_payload_boundary_mismatch")
    return {
        "schema_version": "sno.neural_geometry_pythia70m_finiteness_canary_package_validation.v1",
        "valid": not errors,
        "errors": errors,
        "outcome_status": status,
        "scientific_claim_ready": False,
    }


def write_finiteness_canary_package(
    *,
    repo_root: Path,
    model_snapshot: Path,
    output_dir: Path,
    authorized: bool,
    asset_validator: Callable[[Path], dict[str, Any]] = _validate_model_snapshot,
    canary_worker: Callable[[Path, dict[str, Any]], dict[str, Any]] = _canary_worker,
) -> Path:
    # This guard must remain before path resolution, probing, or output creation.
    require_canary_authorization(authorized)
    repo_root = repo_root.expanduser().resolve()
    model_snapshot = model_snapshot.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    assert_path_outside_repo(output_dir, repo_root)
    if output_dir.exists():
        raise FileExistsError("refusing to overwrite Pythia-70M finiteness canary package")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{output_dir.name}.staging-", dir=output_dir.parent))
    progress: dict[str, Any] = {
        "tokenizer_loaded": False,
        "model_load_count": 0,
        "forward_pass_count": 0,
    }
    started_utc = _utc_now()
    stage = "runtime_and_asset_validation"
    try:
        runtime = _validate_runtime_versions()
        asset_receipt = asset_validator(model_snapshot)
        stage = "three_arm_finiteness_canary"
        result = canary_worker(model_snapshot, progress)
        arm_results = result["arm_results"]
        outcome_status = adjudicate_canary(arm_results)
        receipt = {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "run_id": RUN_ID,
            "outcome_status": outcome_status,
            "evidence_class": "MODEL_FINITENESS_CANARY_METADATA",
            "claim_classification": "canary_metadata_not_reference_or_scientific_evidence",
            "started_utc": started_utc,
            "ended_utc": _utc_now(),
            **progress,
            **asset_receipt,
            "runtime": runtime,
            "public_sentinel_id": result["public_sentinel_id"],
            "public_sentinel_canonical_sha256": PUBLIC_SENTINEL_CANONICAL_SHA256,
            "raw_prompt_text_persisted": False,
            "token_ids_persisted": False,
            "token_count": result["token_count"],
            "token_ids_canonical_sha256": result["token_ids_canonical_sha256"],
            "arm_results": arm_results,
            "raw_payloads_persisted": False,
            "automatic_retry_authorized": False,
            "same_contract_retry_authorized": False,
            "reference_recapture_authorized": False,
            "stage_b_equivalence_authorized": False,
            "pythia12b_load_authorized": False,
            "scientific_claim_ready": False,
        }
    except Exception as exc:  # noqa: BLE001 - preserve bounded canary failure metadata
        receipt = {
            "schema_version": RECEIPT_SCHEMA_VERSION,
            "run_id": RUN_ID,
            "outcome_status": "FAIL_CANARY_OPERATIONAL",
            "evidence_class": "MODEL_FINITENESS_CANARY_METADATA",
            "claim_classification": "canary_operational_failure_not_reference_or_scientific_evidence",
            "failure_stage": stage,
            "error_type": type(exc).__name__,
            "error": str(exc),
            "started_utc": started_utc,
            "ended_utc": _utc_now(),
            **progress,
            "raw_prompt_text_persisted": False,
            "token_ids_persisted": False,
            "raw_payloads_persisted": False,
            "automatic_retry_authorized": False,
            "same_contract_retry_authorized": False,
            "reference_recapture_authorized": False,
            "stage_b_equivalence_authorized": False,
            "pythia12b_load_authorized": False,
            "scientific_claim_ready": False,
        }
    try:
        write_json_object(staging / "finiteness_canary_receipt.json", receipt)
        _write_manifest(staging)
        validation = validate_finiteness_canary_package(staging)
        if validation["valid"] is not True:
            raise RuntimeError("finiteness_canary_package_validation_failed")
        os.replace(staging, output_dir)
        return output_dir
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def validate_main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate the payload-free Pythia-70M finiteness-canary runner."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()
    emit_validation_result(
        validate_finiteness_canary_runner(
            load_json_object(repo_root / CONTRACT_PATH),
            failure_review_contract=load_json_object(
                repo_root / FAILURE_REVIEW_CONTRACT_PATH
            ),
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the separately authorized Pythia-70M attention-path finiteness canary."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--model-snapshot", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(AUTHORIZATION_FLAG, action="store_true")
    args = parser.parse_args()
    package = write_finiteness_canary_package(
        repo_root=args.repo_root,
        model_snapshot=args.model_snapshot,
        output_dir=args.output_dir,
        authorized=args.authorize_pythia70m_attention_path_finiteness_canary_v1,
    )
    print(json.dumps(load_json_object(package / "manifest.json"), sort_keys=True))


if __name__ == "__main__":
    validate_main()
