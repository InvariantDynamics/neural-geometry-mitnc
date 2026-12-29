from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.reference_capture_sentinels import SENTINEL_PROMPTS
from neural_geometry.reference_capture_finiteness_canary_failure_review import (
    CONTRACT_PATH as CANARY_FAILURE_REVIEW_PATH,
    build_finiteness_canary_failure_review,
)
from neural_geometry.reference_capture_v2_runner import (
    CONTRACT_PATH as V2_RUNNER_CONTRACT_PATH,
    LAYER_INDICES,
    MODEL_ID,
    MODEL_REVISION,
    RUNTIME_VERSIONS,
    SOURCE_WEIGHT_SHA256,
    build_reference_capture_v2_runner_contract,
)


SCHEMA_VERSION = "sno.neural_geometry_reference_capture_v3_contract.v1"
VALIDATION_SCHEMA_VERSION = (
    "sno.neural_geometry_reference_capture_v3_contract_validation.v1"
)
CONTRACT_ID = "neural_geometry_reference_capture_v3_contract_v1"
CONTRACT_PATH = Path(
    "protocols/measurement_contracts/neural_geometry_reference_capture_v3_contract_v1.json"
)
PLAN_PATH = Path(
    "docs/plans/neural-geometry-reference-capture-v3-contract-2026-08-09.md"
)
CANARY_FAILURE_REVIEW_CANONICAL_SHA256 = (
    "89150b7bbff810a732c42062f2fc2654d8f257e96ffaaa73d26a8f257edd62a0"
)
V2_RUNNER_CONTRACT_CANONICAL_SHA256 = (
    "b2a1662e376d0b142c99a178b94cfad3350a853f99f74065a71e1379cffe15c6"
)
SENTINEL_PROMPT_CANONICAL_SHA256 = (
    "67d22658bf8d814fe5bc3006763337fe857d4c888e01d683bd1779031b04ae00"
)
EXPECTED_SHAPE = [8, 3, 512]

AUTHORITY_FIELDS = (
    "reference_capture_v3_runner_implementation_authorized",
    "reference_capture_v3_execution_authorized",
    "model_load_or_inference_authorized",
    "stage_b_equivalence_authorized",
    "candidate_recapture_authorized",
    "rpc_listener_or_remote_command_authorized",
    "pythia12b_load_authorized",
    "capacity_jump_execution_authorized",
    "scientific_claim_ready",
)

PLAN_DOCUMENT_MARKERS = (
    "REFERENCE_CAPTURE_V3_CONTRACT_READY_RUNNER_NOT_IMPLEMENTED_EXECUTION_BLOCKED",
    CANARY_FAILURE_REVIEW_CANONICAL_SHA256,
    "MPS_FLOAT16_SDPA",
    "SOURCE_F16_WITNESS_REQUIRED",
    "RUNNER_NOT_IMPLEMENTED",
    "REFERENCE_CAPTURE_V3_EXECUTION_NOT_AUTHORIZED",
    "payload_free_guarded_reference_capture_v3_runner_implementation",
)

GATE_DEFAULTS = {
    "operational_complete": True,
    "tokenization_contract_valid": True,
    "source_f16_finite": True,
    "source_f16_shape_exact": True,
    "source_f16_witness_serialization_exact": True,
    "f16_to_f32_to_f16_bitwise_identity": True,
    "f32_serialization_round_trip_exact": True,
    "prompt_rows_unique": True,
    "selected_layers_nonidentical": True,
    "positive_controls_pass": True,
    "negative_controls_rejected": True,
}


def adjudicate_reference_capture_v3_gates(gates: dict[str, bool]) -> str:
    observed = {**GATE_DEFAULTS, **gates}
    if observed["operational_complete"] is not True:
        return "FAIL_REFERENCE_CAPTURE_V3_OPERATIONAL"
    if observed["tokenization_contract_valid"] is not True:
        return "FAIL_REFERENCE_CAPTURE_V3_TOKENIZATION_CONTRACT"
    if (
        observed["source_f16_finite"] is not True
        or observed["source_f16_shape_exact"] is not True
    ):
        return "FAIL_REFERENCE_CAPTURE_V3_SOURCE_NUMERICS"
    if (
        observed["source_f16_witness_serialization_exact"] is not True
        or observed["f16_to_f32_to_f16_bitwise_identity"] is not True
        or observed["f32_serialization_round_trip_exact"] is not True
    ):
        return "FAIL_REFERENCE_CAPTURE_V3_MATERIALIZATION_IDENTITY"
    if (
        observed["prompt_rows_unique"] is not True
        or observed["selected_layers_nonidentical"] is not True
    ):
        return "FAIL_REFERENCE_CAPTURE_V3_STRUCTURE_SANITY"
    if (
        observed["positive_controls_pass"] is not True
        or observed["negative_controls_rejected"] is not True
    ):
        return "FAIL_REFERENCE_CAPTURE_V3_CONTROL_SENSITIVITY"
    return "PASS_REFERENCE_CAPTURE_V3_SANITY"


def build_synthetic_contract_conformance() -> dict[str, Any]:
    cases = {
        "pass": {},
        "operational": {"operational_complete": False},
        "tokenization": {"tokenization_contract_valid": False},
        "source": {"source_f16_finite": False},
        "materialization": {"f16_to_f32_to_f16_bitwise_identity": False},
        "structure": {"selected_layers_nonidentical": False},
        "controls": {"negative_controls_rejected": False},
    }
    expected = {
        "pass": "PASS_REFERENCE_CAPTURE_V3_SANITY",
        "operational": "FAIL_REFERENCE_CAPTURE_V3_OPERATIONAL",
        "tokenization": "FAIL_REFERENCE_CAPTURE_V3_TOKENIZATION_CONTRACT",
        "source": "FAIL_REFERENCE_CAPTURE_V3_SOURCE_NUMERICS",
        "materialization": "FAIL_REFERENCE_CAPTURE_V3_MATERIALIZATION_IDENTITY",
        "structure": "FAIL_REFERENCE_CAPTURE_V3_STRUCTURE_SANITY",
        "controls": "FAIL_REFERENCE_CAPTURE_V3_CONTROL_SENSITIVITY",
    }
    outcomes = {
        case_id: adjudicate_reference_capture_v3_gates(gates)
        for case_id, gates in cases.items()
    }
    return {
        "schema_version": "sno.neural_geometry_reference_capture_v3_contract_synthetic_conformance.v1",
        "valid": outcomes == expected,
        "outcomes": outcomes,
        "model_cache_read": False,
        "model_or_tokenizer_loaded": False,
        "mps_accessed": False,
        "forward_pass_performed": False,
        "scientific_claim_ready": False,
    }


def build_reference_capture_v3_contract() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "status": "REFERENCE_CAPTURE_V3_CONTRACT_READY_RUNNER_NOT_IMPLEMENTED_EXECUTION_BLOCKED",
        "evidence_class": "PREEXECUTION_REFERENCE_CAPTURE_V3_CONTRACT",
        "claim_classification": (
            "payload_free_contract_not_runner_capture_backend_equivalence_or_scientific_evidence"
        ),
        **{field: False for field in AUTHORITY_FIELDS},
        "predecessor_bindings": {
            "canary_failure_review": {
                "path": str(CANARY_FAILURE_REVIEW_PATH),
                "canonical_sha256": CANARY_FAILURE_REVIEW_CANONICAL_SHA256,
                "required_status": (
                    "FINITENESS_CANARY_RESULT_PRESERVED_EAGER_MPS_FLOAT16_PATH_LOCALIZED"
                ),
                "required_outcome": "CANARY_EAGER_PATH_DIFFERENTIAL_OBSERVED",
            },
            "v2_runner_contract": {
                "path": str(V2_RUNNER_CONTRACT_PATH),
                "canonical_sha256": V2_RUNNER_CONTRACT_CANONICAL_SHA256,
                "failed_execution_immutable": True,
                "reuse_policy": "shape_tokenization_and_package_semantics_only",
            },
        },
        "capture_candidate": {
            "candidate_id": "pythia70m_reference_capture_v3_mps_float16_sdpa",
            "model_id": MODEL_ID,
            "model_revision": MODEL_REVISION,
            "source_weight_sha256": SOURCE_WEIGHT_SHA256,
            "runtime_versions": dict(RUNTIME_VERSIONS),
            "sentinel_prompt_canonical_sha256": SENTINEL_PROMPT_CANONICAL_SHA256,
            "sentinel_ids": [row["sentinel_id"] for row in SENTINEL_PROMPTS],
            "raw_prompt_text_persisted": False,
            "layer_indices": list(LAYER_INDICES),
            "tensor_semantics": [
                "transformers.hidden_states[0][batch_0,final_nonpadding_token,:]",
                "transformers.hidden_states[3][batch_0,final_nonpadding_token,:]",
                "transformers.hidden_states[6][batch_0,final_nonpadding_token,:]",
            ],
            "expected_shape": list(EXPECTED_SHAPE),
            "device": "mps",
            "source_dtype": "float16",
            "attention_implementation": "sdpa",
            "microbatch_size": 1,
            "use_cache": False,
            "sampling": False,
            "eval_mode": True,
            "maximum_model_load_count": 1,
            "maximum_forward_pass_count": 8,
        },
        "ordered_prepublication_gates": [
            {
                "gate_id": "G0_AUTHORITY_AND_ASSET_BINDING",
                "requirements": [
                    "explicit one-shot flag precedes path resolution, cache inspection, output creation, or model-library import",
                    "output directory is absent and outside Git",
                    "model revision, required files, source-weight digest, and runtime versions match exactly",
                ],
            },
            {
                "gate_id": "G1_ATTEMPT_AND_TOKENIZATION_CONTRACT",
                "requirements": [
                    "attempt receipt is written before tokenizer or model load",
                    "all eight public sentinels are processed in frozen order",
                    "every token row is nonempty and row offsets and lengths exactly cover the int32 token file",
                    "raw prompt text is not persisted",
                ],
            },
            {
                "gate_id": "G2_SOURCE_FLOAT16_NUMERICS",
                "requirements": [
                    "each selected final-token vector has exactly 512 float16 elements before dtype conversion",
                    "source-device finiteness count equals element count with zero NaN and infinity",
                    "source maximum absolute value does not exceed 65504",
                    "any failure aborts before float32 capture publication",
                ],
            },
            {
                "gate_id": "G3_MATERIALIZATION_IDENTITY",
                "requirements": [
                    "copy selected source values to an owned contiguous CPU float16 witness without dtype conversion",
                    "serialize source_hidden_states.f16le and verify exact byte round trip",
                    "convert the CPU float16 witness to little-endian float32",
                    "cast the float32 capture back to float16 and require bitwise identity with the CPU witness",
                    "serialize hidden_states.f32le and verify exact byte round trip",
                ],
            },
            {
                "gate_id": "G4_STRUCTURE_AND_CONTROL_SANITY",
                "requirements": [
                    "capture shape is exactly [8,3,512]",
                    "all eight prompt rows are unique",
                    "selected layers are not identical within every prompt",
                    "capture self-identity and both serialized round trips pass exactly",
                    "synthetic NaN, prompt-clone, layer-clone, float16-witness-bit-flip, and float32-round-trip corruptions are rejected",
                ],
            },
            {
                "gate_id": "G5_ATOMIC_PACKAGE_AND_STOP",
                "requirements": [
                    "success and failure packages have exact file sets, SHA-256 hashes, byte sizes, and authority fields",
                    "partial tensors are never published as a success package",
                    "the one-shot result is preserved without retry",
                    "every outcome stops for a separately versioned result review",
                ],
            },
        ],
        "frozen_outcome_order": [
            "FAIL_REFERENCE_CAPTURE_V3_OPERATIONAL",
            "FAIL_REFERENCE_CAPTURE_V3_TOKENIZATION_CONTRACT",
            "FAIL_REFERENCE_CAPTURE_V3_SOURCE_NUMERICS",
            "FAIL_REFERENCE_CAPTURE_V3_MATERIALIZATION_IDENTITY",
            "FAIL_REFERENCE_CAPTURE_V3_STRUCTURE_SANITY",
            "FAIL_REFERENCE_CAPTURE_V3_CONTROL_SENSITIVITY",
            "PASS_REFERENCE_CAPTURE_V3_SANITY",
        ],
        "success_package_contract": {
            "location": "outside_git",
            "atomic_publication_required": True,
            "exact_files": [
                "reference_capture_v3_attempt.json",
                "adapter_capture_manifest.json",
                "token_ids.i32le",
                "source_hidden_states.f16le",
                "hidden_states.f32le",
                "reference_capture_v3_receipt.json",
                "manifest.json",
            ],
            "source_witness": {
                "path": "source_hidden_states.f16le",
                "dtype": "ieee754_float16_little_endian",
                "shape": list(EXPECTED_SHAPE),
                "purpose": "SOURCE_F16_WITNESS_REQUIRED",
            },
            "stage_b_candidate": {
                "path": "hidden_states.f32le",
                "dtype": "ieee754_float32_little_endian",
                "shape": list(EXPECTED_SHAPE),
                "axis_order": ["prompt", "layer", "hidden_dimension"],
            },
            "token_file": {
                "path": "token_ids.i32le",
                "dtype": "signed_int32_little_endian",
                "row_offsets_and_lengths_required": True,
            },
        },
        "failure_package_contract": {
            "location": "outside_git",
            "atomic_publication_required": True,
            "exact_files": [
                "reference_capture_v3_attempt.json",
                "reference_capture_v3_failure.json",
                "manifest.json",
            ],
            "failure_stage_and_error_metadata_required": True,
            "partial_tensor_files_forbidden": True,
            "same_contract_retry_authorized": False,
        },
        "controls": {
            "positive": [
                "capture_self_identity",
                "source_float16_serialized_round_trip_identity",
                "capture_float32_serialized_round_trip_identity",
                "float16_to_float32_to_float16_bitwise_identity",
            ],
            "negative": [
                "synthetic_source_nan_injection",
                "synthetic_prompt_row_clone",
                "synthetic_selected_layer_clone",
                "synthetic_source_float16_witness_bit_flip",
                "synthetic_capture_float32_round_trip_corruption",
            ],
            "scientific_prompt_or_model_result_used_for_control_design": False,
        },
        "preservation_and_next_gate": {
            "v1_reference_and_failure_immutable": True,
            "v2_failure_immutable": True,
            "canary_result_immutable": True,
            "runner_status": "RUNNER_NOT_IMPLEMENTED",
            "execution_status": "REFERENCE_CAPTURE_V3_EXECUTION_NOT_AUTHORIZED",
            "next_eligible_action": (
                "payload_free_guarded_reference_capture_v3_runner_implementation"
            ),
            "runner_implementation_requires_separate_scope": True,
            "runner_validation_will_not_authorize_execution": True,
            "every_execution_outcome_requires_result_review": True,
            "passing_capture_authorizes_stage_b_equivalence": False,
            "passing_capture_authorizes_pythia12b": False,
        },
        "validation_boundary": {
            "contract_only": True,
            "predecessor_contracts_read": True,
            "canary_package_read": False,
            "model_cache_read": False,
            "model_or_tokenizer_loaded": False,
            "model_library_imported": False,
            "mps_accessed": False,
            "forward_pass_performed": False,
            "output_package_written": False,
            "passing_validation_authorizes_runner_implementation": False,
            "passing_validation_authorizes_execution": False,
        },
        "plan_document_required_markers": list(PLAN_DOCUMENT_MARKERS),
    }


def validate_reference_capture_v3_contract(
    contract: dict[str, Any],
    *,
    canary_failure_review: dict[str, Any],
    v2_runner_contract: dict[str, Any],
    plan_text: str,
) -> dict[str, Any]:
    errors: list[str] = []
    if contract != build_reference_capture_v3_contract():
        errors.append("reference_capture_v3_contract_mismatch")
    if contract.get("schema_version") != SCHEMA_VERSION:
        errors.append("reference_capture_v3_schema_version_mismatch")
    if canary_failure_review != build_finiteness_canary_failure_review():
        errors.append("reference_capture_v3_canary_failure_review_mismatch")
    if canonical_json_sha256(canary_failure_review) != CANARY_FAILURE_REVIEW_CANONICAL_SHA256:
        errors.append("reference_capture_v3_canary_failure_review_digest_mismatch")
    if v2_runner_contract != build_reference_capture_v2_runner_contract():
        errors.append("reference_capture_v3_v2_runner_contract_mismatch")
    if canonical_json_sha256(v2_runner_contract) != V2_RUNNER_CONTRACT_CANONICAL_SHA256:
        errors.append("reference_capture_v3_v2_runner_contract_digest_mismatch")
    if canonical_json_sha256(SENTINEL_PROMPTS) != SENTINEL_PROMPT_CANONICAL_SHA256:
        errors.append("reference_capture_v3_sentinel_fixture_digest_mismatch")
    for field in AUTHORITY_FIELDS:
        if contract.get(field) is not False:
            errors.append(f"reference_capture_v3_contract_must_not_set:{field}")
    missing_markers = [marker for marker in PLAN_DOCUMENT_MARKERS if marker not in plan_text]
    if missing_markers:
        errors.append("reference_capture_v3_plan_document_binding_mismatch")
    synthetic = build_synthetic_contract_conformance()
    if synthetic["valid"] is not True:
        errors.append("reference_capture_v3_synthetic_contract_conformance_failed")
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": errors,
        "status": contract.get("status"),
        "contract_canonical_sha256": canonical_json_sha256(contract),
        "plan_document_bound": not missing_markers,
        "synthetic_conformance": synthetic,
        "canary_package_read": False,
        "model_cache_read": False,
        "model_or_tokenizer_loaded": False,
        "model_library_imported": False,
        "mps_accessed": False,
        "forward_pass_performed": False,
        "output_package_written": False,
        "runner_implementation_authorized": False,
        "execution_authorized": False,
        "stage_b_equivalence_authorized": False,
        "scientific_claim_ready": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate the payload-free Pythia-70M reference-capture v3 contract."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()
    emit_validation_result(
        validate_reference_capture_v3_contract(
            load_json_object(repo_root / CONTRACT_PATH),
            canary_failure_review=load_json_object(repo_root / CANARY_FAILURE_REVIEW_PATH),
            v2_runner_contract=load_json_object(repo_root / V2_RUNNER_CONTRACT_PATH),
            plan_text=(repo_root / PLAN_PATH).read_text(encoding="utf-8"),
        )
    )


if __name__ == "__main__":
    main()
