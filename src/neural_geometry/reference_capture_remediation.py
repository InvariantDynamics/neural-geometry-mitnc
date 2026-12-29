from __future__ import annotations

import argparse
import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.cli_validation import emit_validation_result


SCHEMA_VERSION = "sno.neural_geometry_reference_capture_remediation.v1"
VALIDATION_SCHEMA_VERSION = (
    "sno.neural_geometry_reference_capture_remediation_validation.v1"
)
CONTRACT_ID = "neural_geometry_reference_capture_remediation_v1"
CONTRACT_PATH = Path(
    "protocols/measurement_contracts/"
    "neural_geometry_reference_capture_remediation_v1.json"
)
REFERENCE_CAPTURE_PROMPT_COUNT = 8
REFERENCE_CAPTURE_LAYER_COUNT = 3
REFERENCE_CAPTURE_HIDDEN_SIZE = 512
FLOAT16_MAXIMUM_FINITE_VALUE = float(np.finfo(np.float16).max)

AUTHORITY_FIELDS = (
    "reference_recapture_authorized",
    "model_load_or_inference_authorized",
    "candidate_recapture_authorized",
    "rpc_listener_or_remote_command_authorized",
    "pythia12b_load_authorized",
    "capacity_jump_execution_authorized",
    "scientific_claim_ready",
)


def _row_sha256(row: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(row).tobytes()).hexdigest()


def materialize_mps_float16_tensor(tensor: Any) -> np.ndarray:
    """Materialize an MPS float16 tensor through a staged CPU copy and cast.

    The device transfer and dtype conversion intentionally remain separate. The
    returned NumPy array owns its memory so its contents cannot alias a temporary
    Torch tensor.
    """

    import torch

    if tensor.device.type != "mps":
        raise ValueError("reference_materialization_requires_mps_tensor")
    if tensor.dtype != torch.float16:
        raise ValueError("reference_materialization_requires_float16_tensor")
    return tensor.detach().cpu().to(dtype=torch.float32).numpy().copy()


def evaluate_capture_sanity(
    hidden: np.ndarray,
    *,
    expected_prompt_count: int,
    expected_layer_count: int,
    expected_hidden_size: int | None = None,
    source_maximum_absolute_value: float | None = None,
) -> dict[str, Any]:
    errors: list[str] = []
    expected_shape = [expected_prompt_count, expected_layer_count]
    if expected_hidden_size is not None:
        expected_shape.append(expected_hidden_size)
    shape = list(hidden.shape)
    shape_valid = (
        hidden.ndim == 3
        and shape[:2] == expected_shape[:2]
        and (expected_hidden_size is None or shape[2] == expected_hidden_size)
    )
    if not shape_valid:
        errors.append("capture_shape_mismatch")

    finite_fraction = float(np.isfinite(hidden).mean()) if hidden.size else 0.0
    if finite_fraction != 1.0:
        errors.append("capture_nonfinite_values")

    maximum_absolute_value = (
        float(np.max(np.abs(hidden.astype(np.float64)))) if hidden.size else float("nan")
    )
    magnitude_valid = (
        source_maximum_absolute_value is None
        or (
            np.isfinite(maximum_absolute_value)
            and maximum_absolute_value <= source_maximum_absolute_value
        )
    )
    if not magnitude_valid:
        errors.append("capture_exceeds_source_dtype_finite_range")

    unique_prompt_count = 0
    all_layers_identical_prompt_indices: list[int] = []
    if hidden.ndim == 3:
        unique_prompt_count = len({_row_sha256(row) for row in hidden})
        if unique_prompt_count != hidden.shape[0]:
            errors.append("capture_prompt_rows_not_unique")
        if hidden.shape[1] >= 2:
            all_layers_identical_prompt_indices = [
                prompt_index
                for prompt_index, row in enumerate(hidden)
                if all(np.array_equal(row[0], row[index]) for index in range(1, row.shape[0]))
            ]
            if all_layers_identical_prompt_indices:
                errors.append("capture_prompt_layers_identical")
        else:
            errors.append("capture_layer_diversity_uncheckable")

    serialized_round_trip_identity = False
    wrong_layer_mapping_rejected = False
    if hidden.ndim == 3 and hidden.shape[1] >= 2:
        as_float32 = hidden.astype("<f4", copy=True)
        round_trip = np.frombuffer(as_float32.tobytes(), dtype="<f4").reshape(
            as_float32.shape
        )
        serialized_round_trip_identity = bool(np.array_equal(as_float32, round_trip))
        swapped = as_float32[:, [1, 0, *range(2, as_float32.shape[1])], :]
        wrong_layer_mapping_rejected = not np.array_equal(as_float32, swapped)
    if not serialized_round_trip_identity:
        errors.append("serialized_round_trip_identity_failed")
    if not wrong_layer_mapping_rejected:
        errors.append("wrong_layer_mapping_not_rejected")

    return {
        "schema_version": "sno.neural_geometry_capture_sanity.v1",
        "valid": not errors,
        "errors": errors,
        "shape": shape,
        "expected_shape": expected_shape,
        "shape_valid": shape_valid,
        "finite_value_fraction": finite_fraction,
        "maximum_absolute_value": maximum_absolute_value,
        "source_maximum_absolute_value": source_maximum_absolute_value,
        "magnitude_valid": magnitude_valid,
        "unique_prompt_count": unique_prompt_count,
        "expected_unique_prompt_count": expected_prompt_count,
        "all_layers_identical_prompt_indices": all_layers_identical_prompt_indices,
        "serialized_round_trip_identity": serialized_round_trip_identity,
        "wrong_layer_mapping_rejected": wrong_layer_mapping_rejected,
        "scientific_claim_ready": False,
    }


def build_reference_capture_remediation_contract() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "status": "REFERENCE_CAPTURE_DEFECT_CONFIRMED_RECAPTURE_BLOCKED",
        "evidence_class": "PAYLOAD_FREE_OPERATIONAL_REMEDIATION",
        "claim_classification": (
            "reference_materialization_defect_not_backend_equivalence_or_scientific_evidence"
        ),
        **{field: False for field in AUTHORITY_FIELDS},
        "failed_run_binding": {
            "run_id": "pythia70m-adapter-stage-b-equivalence-20260806-v1",
            "failure_review_sha256": (
                "fb33e8c940103a5a510e5f5ba94973505de397bb36acd977bb8d3df4c5314f0e"
            ),
            "execution_harness_sha256": (
                "59599c9b6df77a07b6fc8684cfbd99052decaa65e3035e31401bb87e99ab7453"
            ),
            "reference_manifest_sha256": (
                "b653ab09da4cfcc5fd59560cb2fdce9125771721bd23e308295dac33829edec1"
            ),
            "reference_hidden_state_sha256": (
                "76305e4956fc439d4513229bb9006631dd014cf65aeb1ca626b000415505b703"
            ),
            "single_host_manifest_sha256": (
                "02bbc43736c383cd46754d464c30b3a4c59c90e5d3e34009e693faf3a7f510ce"
            ),
            "failed_capture_immutable": True,
            "automatic_retry_performed": False,
        },
        "causal_adjudication": {
            "status": "CONFIRMED_MPS_FUSED_VIEW_TRANSFER_AND_CAST_CORRUPTION",
            "scope": "observed_current_runtime_and_exact_capture_expression_only",
            "current_runtime": {
                "macos": "26.5.2 (25F84)",
                "python": "3.12.13",
                "numpy": "2.4.5",
                "torch": "2.12.0",
            },
            "defective_expression": (
                "tensor.detach().to(device='cpu', dtype=torch.float32).numpy()"
            ),
            "remediated_expression": (
                "tensor.detach().cpu().to(dtype=torch.float32).numpy().copy()"
            ),
            "synthetic_control": {
                "model_or_tokenizer_loaded": False,
                "forward_pass_performed": False,
                "shape": [8, 3, 512],
                "defective_path_exact_identity": False,
                "defective_path_unique_prompt_count": 2,
                "staged_cpu_then_float_exact_identity": True,
                "staged_cpu_then_float_unique_prompt_count": 8,
                "torch_stack_then_transfer_exact_identity": True,
                "serialized_round_trip_identity": True,
            },
            "interpretation": (
                "A deterministic non-model MPS tensor reproduced the prompt collapse under the exact fused indexed-view transfer and cast. Separating the CPU transfer from the float32 cast restored exact identity. This supports an operational materialization defect and does not adjudicate model or backend equivalence."
            ),
        },
        "remediation": {
            "required_materialization_helper": (
                "neural_geometry.reference_capture_remediation.materialize_mps_float16_tensor"
            ),
            "forbid_fused_mps_view_device_and_dtype_conversion": True,
            "require_owned_numpy_copy": True,
            "require_prepublication_sanity_gate": True,
            "required_sanity_gates": {
                "shape": [
                    REFERENCE_CAPTURE_PROMPT_COUNT,
                    REFERENCE_CAPTURE_LAYER_COUNT,
                    REFERENCE_CAPTURE_HIDDEN_SIZE,
                ],
                "finite_value_fraction": 1.0,
                "maximum_absolute_value": FLOAT16_MAXIMUM_FINITE_VALUE,
                "unique_prompt_count": REFERENCE_CAPTURE_PROMPT_COUNT,
                "all_prompt_layers_identical_count": 0,
                "serialized_round_trip_identity": True,
                "wrong_layer_mapping_rejected": True,
            },
            "magnitude_gate_basis": (
                "A correctly materialized finite float16 source value cannot exceed the IEEE 754 binary16 maximum finite value."
            ),
            "sanity_gates_are_equivalence_thresholds": False,
            "sanity_gates_authorize_scientific_claims": False,
        },
        "preservation_and_next_gate": {
            "failed_reference_capture_rewrite_forbidden": True,
            "failed_stage_b_result_rewrite_forbidden": True,
            "candidate_recapture_required": False,
            "next_eligible_action": (
                "separately_authorized_one_shot_pythia70m_reference_recapture_v2"
            ),
            "next_action_requires_separate_authorization": True,
            "successful_sanity_gate_authorizes_equivalence": False,
            "successful_sanity_gate_authorizes_pythia12b": False,
        },
        "validation_boundary": {
            "contract_validation_reads_experiment_payloads": False,
            "contract_validation_loads_model_or_tokenizer": False,
            "contract_validation_uses_mps": False,
            "passing_validation_authorizes_execution": False,
        },
    }


def validate_reference_capture_remediation(
    contract: dict[str, Any],
) -> dict[str, Any]:
    errors: list[str] = []
    if contract != build_reference_capture_remediation_contract():
        errors.append("reference_capture_remediation_contract_mismatch")
    if contract.get("schema_version") != SCHEMA_VERSION:
        errors.append("reference_capture_remediation_schema_version_mismatch")
    for field in AUTHORITY_FIELDS:
        if contract.get(field) is not False:
            errors.append(f"reference_capture_remediation_must_not_set:{field}")
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": errors,
        "status": contract.get("status"),
        "contract_canonical_sha256": canonical_json_sha256(contract),
        "model_or_tokenizer_accessed": False,
        "experiment_payload_accessed": False,
        "mps_accessed": False,
        "scientific_claim_ready": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate the payload-free Pythia-70M reference-capture remediation."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    contract = load_json_object(args.repo_root.resolve() / CONTRACT_PATH)
    emit_validation_result(validate_reference_capture_remediation(contract))


if __name__ == "__main__":
    main()
