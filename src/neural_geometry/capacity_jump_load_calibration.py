from __future__ import annotations

import argparse
import gc
import importlib.metadata
import json
import multiprocessing
import os
import platform
import queue as queue_module
import resource
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Mapping

from neural_geometry.artifact_io import (
    assert_path_outside_repo,
    load_json_object,
    write_json_object,
)
from neural_geometry.capacity_jump_analysis_runner_contract import CONTRACT_PATH
from neural_geometry.capacity_jump_asset_binding import (
    require_real_snapshot_asset_attestation_integration,
)
from neural_geometry.capacity_jump_preregistration import (
    MODEL_REGISTRY_PATH,
    SPEC_PATH as PREREGISTRATION_PATH,
)
from neural_geometry.capacity_jump_resource_readiness import (
    AMENDMENT_CANONICAL_SHA256,
    AMENDMENT_ID,
    AMENDMENT_PATH,
    GIB,
    LOAD_CALIBRATION_AUTHORIZATION_FLAG,
    LOAD_CALIBRATION_FILENAME,
    LOAD_CALIBRATION_MANIFEST_FILENAME,
    LOAD_CALIBRATION_MANIFEST_SCHEMA_VERSION,
    LOAD_CALIBRATION_PACKAGE_FILES,
    LOAD_CALIBRATION_SCHEMA_VERSION,
    LOAD_CALIBRATOR_IMPLEMENTATION_ID,
    MODEL_WEIGHT_CONTRACT,
    validate_load_calibration_package,
    validate_load_calibration_receipt,
    validate_resource_readiness_amendment,
    validate_snapshot_against_weight_contract,
)
from neural_geometry.capacity_jump_runner import mac_memory_snapshot
from neural_geometry.cli_validation import emit_validation_result


CALIBRATOR_IMPLEMENTATION_ID = LOAD_CALIBRATOR_IMPLEMENTATION_ID
CALIBRATOR_CONFIGURATION: dict[str, Any] = {
    "implementation_id": CALIBRATOR_IMPLEMENTATION_ID,
    "resource_amendment_id": AMENDMENT_ID,
    "resource_amendment_sha256": AMENDMENT_CANONICAL_SHA256,
    "model_order": ["pythia410m", "pythia12b"],
    "device": "mps",
    "dtype": "float16",
    "local_files_only": True,
    "preload_available_memory_floor_bytes": 8 * GIB,
    "after_load_available_memory_floor_bytes": 8 * GIB,
    "preload_swap_used_bytes_required": 0,
    "swap_delta_bytes_maximum": 0,
    "post_child_recovery_fraction": 0.9,
    "forward_pass_count": 0,
}


def require_load_calibration_authorization(authorized: bool) -> None:
    if authorized is not True:
        raise PermissionError(
            "capacity-jump load calibration requires separate explicit authorization"
        )


def _model_snapshot_path(cache_root: Path, model_id: str, revision: str) -> Path:
    return cache_root / ("models--" + model_id.replace("/", "--")) / "snapshots" / revision


def _host_identity(
    run_command: Callable[..., subprocess.CompletedProcess[str]] = subprocess.run,
) -> dict[str, Any]:
    def read(command: list[str]) -> str:
        return run_command(command, check=True, capture_output=True, text=True).stdout.strip()

    return {
        "hostname": platform.node(),
        "hardware_model": read(["sysctl", "-n", "hw.model"]),
        "physical_memory_bytes": int(read(["sysctl", "-n", "hw.memsize"])),
        "python_version": platform.python_version(),
        "torch_version": importlib.metadata.version("torch"),
        "transformers_version": importlib.metadata.version("transformers"),
        "device": "mps",
        "dtype": "float16",
    }


def _gate_conditions(row: Mapping[str, Any]) -> dict[str, bool]:
    return {
        "physical_memory_screen": int(row["physical_memory_bytes"])
        >= int(row["weight_receipt"]["physical_memory_screen_minimum_bytes"]),
        "preload_available_floor": int(row["preload_available_memory_bytes"])
        >= 8 * GIB,
        "baseline_swap_zero": int(row["preload_swap_used_bytes"]) == 0,
        "runtime_available_floor": int(row["after_load_available_memory_bytes"])
        >= 8 * GIB,
        "swap_delta_zero": int(row["after_load_swap_used_bytes"])
        <= int(row["preload_swap_used_bytes"])
        and int(row["post_child_swap_used_bytes"])
        <= int(row["preload_swap_used_bytes"]),
        "child_exit": row["child_exitcode"] == 0,
        "post_child_recovery": int(row["post_child_available_memory_bytes"])
        >= int(0.9 * int(row["preload_available_memory_bytes"])),
        "model_load_completed": row["model_load_completed"] is True,
        "forward_pass_count_zero": row["forward_pass_count"] == 0,
    }


def _finalize_model_row(row: dict[str, Any]) -> dict[str, Any]:
    conditions = _gate_conditions(row)
    row["gate_conditions"] = conditions
    row["load_calibration_passed"] = all(conditions.values())
    return row


def build_synthetic_load_calibration_receipt() -> dict[str, Any]:
    model_receipts: list[dict[str, Any]] = []
    for index, model_key in enumerate(("pythia410m", "pythia12b")):
        contract = MODEL_WEIGHT_CONTRACT[model_key]
        weight_receipt = {
            key: contract[key]
            for key in (
                "selected_format",
                "selected_weight_files",
                "selected_weight_bytes",
                "physical_memory_screen_minimum_bytes",
            )
        }
        preload = (18 - index) * GIB
        model_receipts.append(
            _finalize_model_row(
                {
                    "model_key": model_key,
                    "model_id": contract["model_id"],
                    "revision": contract["revision"],
                    "weight_receipt": weight_receipt,
                    "host_identity": {
                        "hostname": "synthetic-capacity-host",
                        "hardware_model": "SyntheticMac1,1",
                        "physical_memory_bytes": 36 * GIB,
                        "python_version": "synthetic",
                        "torch_version": "synthetic",
                        "transformers_version": "synthetic",
                        "device": "mps",
                        "dtype": "float16",
                    },
                    "physical_memory_bytes": 36 * GIB,
                    "preload_available_memory_bytes": preload,
                    "preload_swap_used_bytes": 0,
                    "after_load_available_memory_bytes": 9 * GIB,
                    "after_load_swap_used_bytes": 0,
                    "post_child_available_memory_bytes": preload,
                    "post_child_swap_used_bytes": 0,
                    "peak_child_rss_bytes": contract["selected_weight_bytes"] + 2 * GIB,
                    "child_exitcode": 0,
                    "model_load_completed": True,
                    "forward_pass_count": 0,
                }
            )
        )
    return {
        "schema_version": LOAD_CALIBRATION_SCHEMA_VERSION,
        "evidence_class": "SYNTHETIC_LOAD_CALIBRATOR_SOFTWARE_CONFORMANCE",
        "claim_classification": "synthetic_resource_receipt_not_model_or_scientific_evidence",
        "resource_amendment_id": AMENDMENT_ID,
        "resource_amendment_sha256": AMENDMENT_CANONICAL_SHA256,
        "calibrator_implementation_id": CALIBRATOR_IMPLEMENTATION_ID,
        "synthetic_only": True,
        "outcome_status": "PASS",
        "model_order": ["pythia410m", "pythia12b"],
        "model_receipts": model_receipts,
        "all_models_passed": True,
        "prompt_accessed": False,
        "model_inference_used": False,
        "activation_or_logits_generated": False,
        "scientific_one_shot_consumed": False,
        "capacity_one_shot_authorized": False,
        "stage2g_role_reopened": False,
        "scientific_claim_ready": False,
        "automatic_retry_authorized": False,
        "real_snapshot_asset_attestation_bound": False,
        "load_calibration_execution_ready": False,
        "next_step": "separate_authority_bearing_real_snapshot_asset_attestation",
    }


def _load_worker(
    result_queue: Any,
    *,
    authorized: bool,
    model_spec: dict[str, Any],
    cache_root: str,
    device: str,
    preload_swap_used_bytes: int,
) -> None:
    try:
        require_load_calibration_authorization(authorized)
        import torch
        from transformers import AutoModelForCausalLM

        if device != "mps" or not torch.backends.mps.is_available():
            raise RuntimeError("load calibration requires an available MPS device")
        model = AutoModelForCausalLM.from_pretrained(
            model_spec["model_id"],
            revision=model_spec["revision"],
            cache_dir=cache_root,
            local_files_only=True,
            torch_dtype=torch.float16,
        )
        model.to(device)
        model.eval()
        memory = mac_memory_snapshot()
        peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        result_queue.put(
            {
                "valid": True,
                "after_load_available_memory_bytes": memory["available_memory_bytes"],
                "after_load_swap_used_bytes": memory["swap_used_bytes"],
                "peak_child_rss_bytes": peak_rss,
                "model_load_completed": True,
                "forward_pass_count": 0,
                "preload_swap_used_bytes": preload_swap_used_bytes,
            }
        )
        del model
        gc.collect()
        torch.mps.empty_cache()
    except Exception as exc:  # noqa: BLE001 - child returns only sanitized failure metadata
        result_queue.put(
            {
                "valid": False,
                "error_type": type(exc).__name__,
                "model_load_completed": False,
                "forward_pass_count": 0,
            }
        )


def _run_child(
    *, model_spec: dict[str, Any], cache_root: Path, preload_swap_used_bytes: int
) -> tuple[dict[str, Any], int]:
    context = multiprocessing.get_context("spawn")
    result_queue = context.Queue()
    process = context.Process(
        target=_load_worker,
        kwargs={
            "result_queue": result_queue,
            "authorized": True,
            "model_spec": model_spec,
            "cache_root": str(cache_root),
            "device": "mps",
            "preload_swap_used_bytes": preload_swap_used_bytes,
        },
    )
    process.start()
    while True:
        try:
            result = result_queue.get(timeout=5)
            break
        except queue_module.Empty:
            if not process.is_alive():
                process.join()
                raise RuntimeError(
                    f"load calibration child exited with {process.exitcode} without receipt"
                )
    process.join(timeout=30)
    if process.is_alive():
        process.terminate()
        process.join(timeout=30)
        raise RuntimeError("load calibration child did not exit after receipt")
    return result, int(process.exitcode or 0)


def _manifest_for_receipt(receipt_path: Path) -> dict[str, Any]:
    import hashlib

    digest = hashlib.sha256(receipt_path.read_bytes()).hexdigest()
    return {
        "schema_version": LOAD_CALIBRATION_MANIFEST_SCHEMA_VERSION,
        "resource_amendment_id": AMENDMENT_ID,
        "resource_amendment_sha256": AMENDMENT_CANONICAL_SHA256,
        "exact_file_set": sorted(LOAD_CALIBRATION_PACKAGE_FILES),
        "receipt": {
            "path": LOAD_CALIBRATION_FILENAME,
            "sha256": digest,
            "size_bytes": receipt_path.stat().st_size,
        },
        "model_inference_used": False,
        "capacity_one_shot_authorized": False,
        "scientific_claim_ready": False,
    }


def _write_package(
    *, output_dir: Path, repo_root: Path, receipt: dict[str, Any]
) -> Path:
    staging = Path(
        tempfile.mkdtemp(prefix=f".{output_dir.name}.staging-", dir=output_dir.parent)
    )
    try:
        write_json_object(staging / LOAD_CALIBRATION_FILENAME, receipt)
        write_json_object(
            staging / LOAD_CALIBRATION_MANIFEST_FILENAME,
            _manifest_for_receipt(staging / LOAD_CALIBRATION_FILENAME),
        )
        validation = validate_load_calibration_package(staging, repo_root=repo_root)
        if validation["valid"] is not True:
            raise ValueError("load calibration package failed producer validation")
        os.replace(staging, output_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return output_dir


def _failure_receipt(
    *, model_receipts: list[dict[str, Any]], error: Exception, stage: str
) -> dict[str, Any]:
    return {
        "schema_version": LOAD_CALIBRATION_SCHEMA_VERSION,
        "evidence_class": "CAPACITY_JUMP_LOAD_CALIBRATION_OPERATIONAL_FAILURE",
        "claim_classification": "load_calibration_failure_not_model_or_scientific_evidence",
        "resource_amendment_id": AMENDMENT_ID,
        "resource_amendment_sha256": AMENDMENT_CANONICAL_SHA256,
        "calibrator_implementation_id": CALIBRATOR_IMPLEMENTATION_ID,
        "synthetic_only": False,
        "outcome_status": "FAIL_OPERATIONAL",
        "failure_code": type(error).__name__,
        "failure_stage": stage,
        "model_order": ["pythia410m", "pythia12b"],
        "model_receipts": model_receipts,
        "all_models_passed": False,
        "prompt_accessed": False,
        "model_inference_used": False,
        "activation_or_logits_generated": False,
        "scientific_one_shot_consumed": False,
        "capacity_one_shot_authorized": False,
        "stage2g_role_reopened": False,
        "scientific_claim_ready": False,
        "automatic_retry_authorized": False,
        "next_step": "stop_preserve_receipt_and_require_new_explicit_decision",
    }


def write_load_calibration_package(
    *,
    repo_root: Path,
    output_dir: Path,
    hf_hub_cache: Path,
    authorize_capacity_jump_load_calibration: bool,
    memory_probe: Callable[[], dict[str, int]] = mac_memory_snapshot,
    host_probe: Callable[[], dict[str, Any]] = _host_identity,
    child_runner: Callable[..., tuple[dict[str, Any], int]] = _run_child,
) -> Path:
    # Authorization intentionally precedes output, hardware, cache, or model access.
    require_load_calibration_authorization(authorize_capacity_jump_load_calibration)
    require_real_snapshot_asset_attestation_integration()
    root = repo_root.resolve()
    output = output_dir.expanduser().resolve()
    cache = hf_hub_cache.expanduser().resolve()
    assert_path_outside_repo(output, root)
    assert_path_outside_repo(cache, root)
    if output.exists():
        raise FileExistsError("load calibration output directory must not already exist")
    model_receipts: list[dict[str, Any]] = []
    stage = "static_contract_and_host_preflight"
    try:
        amendment = load_json_object(root / AMENDMENT_PATH)
        analysis_contract = load_json_object(root / CONTRACT_PATH)
        preregistration = load_json_object(root / PREREGISTRATION_PATH)
        registry = load_json_object(root / MODEL_REGISTRY_PATH)
        amendment_validation = validate_resource_readiness_amendment(
            amendment,
            analysis_contract=analysis_contract,
            preregistration=preregistration,
            model_registry=registry,
        )
        if amendment_validation["valid"] is not True:
            raise ValueError("load calibration resource amendment mismatch")
        registry_models = {row["model_key"]: row for row in registry["models"]}
        host = host_probe()
        physical_memory = int(host["physical_memory_bytes"])
        weight_receipts: dict[str, dict[str, Any]] = {}
        for model_key in ("pythia410m", "pythia12b"):
            spec = registry_models[model_key]
            snapshot = _model_snapshot_path(cache, spec["model_id"], spec["revision"])
            weight_receipts[model_key] = validate_snapshot_against_weight_contract(
                snapshot, model_key=model_key
            )
            if physical_memory < weight_receipts[model_key][
                "physical_memory_screen_minimum_bytes"
            ]:
                raise RuntimeError(f"{model_key} physical-memory feasibility screen failed")
        initial = memory_probe()
        if initial["available_memory_bytes"] < 8 * GIB:
            raise RuntimeError("load calibration preload available-memory floor failed")
        if initial["swap_used_bytes"] != 0:
            raise RuntimeError("load calibration requires zero baseline swap")
        for model_key in ("pythia410m", "pythia12b"):
            stage = f"{model_key}_load_only_child"
            spec = registry_models[model_key]
            preload = memory_probe()
            if preload["available_memory_bytes"] < 8 * GIB:
                raise RuntimeError("load calibration preload available-memory floor failed")
            if preload["swap_used_bytes"] != 0:
                raise RuntimeError("load calibration requires zero baseline swap")
            result, exitcode = child_runner(
                model_spec=spec,
                cache_root=cache,
                preload_swap_used_bytes=preload["swap_used_bytes"],
            )
            post = memory_probe()
            row = _finalize_model_row(
                {
                    "model_key": model_key,
                    "model_id": spec["model_id"],
                    "revision": spec["revision"],
                    "weight_receipt": weight_receipts[model_key],
                    "host_identity": host,
                    "physical_memory_bytes": physical_memory,
                    "preload_available_memory_bytes": preload["available_memory_bytes"],
                    "preload_swap_used_bytes": preload["swap_used_bytes"],
                    "after_load_available_memory_bytes": result.get(
                        "after_load_available_memory_bytes", 0
                    ),
                    "after_load_swap_used_bytes": result.get(
                        "after_load_swap_used_bytes", preload["swap_used_bytes"]
                    ),
                    "post_child_available_memory_bytes": post["available_memory_bytes"],
                    "post_child_swap_used_bytes": post["swap_used_bytes"],
                    "peak_child_rss_bytes": result.get("peak_child_rss_bytes", 0),
                    "child_exitcode": exitcode,
                    "model_load_completed": result.get("model_load_completed", False),
                    "forward_pass_count": result.get("forward_pass_count", 0),
                }
            )
            model_receipts.append(row)
            if result.get("valid") is not True or row["load_calibration_passed"] is not True:
                raise RuntimeError(
                    f"{model_key} load-only calibration failed:{result.get('error_type', 'resource_gate')}"
                )
        receipt = {
            "schema_version": LOAD_CALIBRATION_SCHEMA_VERSION,
            "evidence_class": "INSTRUMENTED_CAPACITY_JUMP_LOAD_ONLY_CALIBRATION",
            "claim_classification": "load_only_resource_evidence_not_inference_or_scientific_evidence",
            "resource_amendment_id": AMENDMENT_ID,
            "resource_amendment_sha256": AMENDMENT_CANONICAL_SHA256,
            "calibrator_implementation_id": CALIBRATOR_IMPLEMENTATION_ID,
            "synthetic_only": False,
            "outcome_status": "PASS",
            "model_order": ["pythia410m", "pythia12b"],
            "model_receipts": model_receipts,
            "all_models_passed": True,
            "prompt_accessed": False,
            "model_inference_used": False,
            "activation_or_logits_generated": False,
            "scientific_one_shot_consumed": False,
            "capacity_one_shot_authorized": False,
            "stage2g_role_reopened": False,
            "scientific_claim_ready": False,
            "automatic_retry_authorized": False,
            "next_step": "review_exact_load_calibration_before_capacity_one_shot_decision",
        }
    except Exception as exc:  # noqa: BLE001 - preserve authorized operational failure
        receipt = _failure_receipt(
            model_receipts=model_receipts, error=exc, stage=stage
        )
    return _write_package(output_dir=output, repo_root=root, receipt=receipt)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Validate load-calibrator software using synthetic receipts only."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--package-dir", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.package_dir is None:
            report = validate_load_calibration_receipt(
                build_synthetic_load_calibration_receipt()
            )
            report.update(
                {
                    "synthetic_only": True,
                    "model_cache_read": False,
                    "hardware_memory_read": False,
                    "model_loaded": False,
                    "model_inference_used": False,
                    "load_calibration_authorized": False,
                    "capacity_one_shot_authorized": False,
                    "real_snapshot_asset_attestation_bound": False,
                    "load_calibration_execution_ready": False,
                    "next_step": "separate_authority_bearing_real_snapshot_asset_attestation",
                }
            )
        else:
            report = validate_load_calibration_package(
                args.package_dir, repo_root=args.repo_root.resolve()
            )
    except (OSError, RuntimeError, TypeError, ValueError, json.JSONDecodeError) as exc:
        report = {
            "schema_version": "sno.neural_geometry_capacity_jump_load_calibrator_preflight.v1",
            "valid": False,
            "errors": [f"load_calibrator_preflight_error:{type(exc).__name__}:{exc}"],
            "synthetic_only": True,
            "model_cache_read": False,
            "hardware_memory_read": False,
            "model_loaded": False,
            "model_inference_used": False,
            "load_calibration_authorized": False,
            "capacity_one_shot_authorized": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(report)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Run separately authorized instrumented load-only calibration."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hf-hub-cache", type=Path, required=True)
    parser.add_argument(LOAD_CALIBRATION_AUTHORIZATION_FLAG, action="store_true")
    args = parser.parse_args(argv)
    try:
        package = write_load_calibration_package(
            repo_root=args.repo_root,
            output_dir=args.output_dir,
            hf_hub_cache=args.hf_hub_cache,
            authorize_capacity_jump_load_calibration=(
                args.authorize_capacity_jump_load_calibration
            ),
        )
        receipt = load_json_object(package / LOAD_CALIBRATION_FILENAME)
        report = {
            "schema_version": "sno.neural_geometry.capacity_jump_load_calibration_execution.v1",
            "valid": receipt["outcome_status"] == "PASS",
            "package_dir": str(package),
            "outcome_status": receipt["outcome_status"],
            "scientific_one_shot_consumed": False,
            "capacity_one_shot_authorized": False,
            "automatic_retry_authorized": False,
            "scientific_claim_ready": False,
        }
    except (OSError, PermissionError, RuntimeError, TypeError, ValueError) as exc:
        report = {
            "schema_version": "sno.neural_geometry.capacity_jump_load_calibration_execution.v1",
            "valid": False,
            "errors": [f"load_calibration_execution_error:{type(exc).__name__}:{exc}"],
            "scientific_one_shot_consumed": False,
            "capacity_one_shot_authorized": False,
            "automatic_retry_authorized": False,
            "scientific_claim_ready": False,
        }
    emit_validation_result(report)


if __name__ == "__main__":
    main()
