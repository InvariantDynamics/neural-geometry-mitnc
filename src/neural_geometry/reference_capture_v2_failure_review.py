from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.cli_validation import emit_validation_result


SCHEMA_VERSION = "sno.neural_geometry_reference_capture_v2_failure_review.v1"
VALIDATION_SCHEMA_VERSION = (
    "sno.neural_geometry_reference_capture_v2_failure_review_validation.v1"
)
CONTRACT_ID = "neural_geometry_reference_capture_v2_failure_review_v1"
CONTRACT_PATH = Path(
    "protocols/measurement_contracts/"
    "neural_geometry_reference_capture_v2_failure_review_v1.json"
)
REVIEW_PATH = Path(
    "docs/reviews/pythia70m-reference-capture-v2-failure-review-2026-08-07.md"
)

AUTHORITY_FIELDS = (
    "same_contract_retry_authorized",
    "reference_recapture_authorized",
    "attention_path_canary_authorized",
    "stage_b_equivalence_authorized",
    "candidate_recapture_authorized",
    "rpc_listener_or_remote_command_authorized",
    "pythia12b_load_authorized",
    "capacity_jump_execution_authorized",
    "scientific_claim_ready",
)

REVIEW_DOCUMENT_MARKERS = (
    "FAIL_REFERENCE_CAPTURE_V2_OPERATIONAL",
    "e6818426cdb693271dbf8b3cab4cbe14437e426271c28e63f179945f0b9a9c3a",
    "CONFIRMED_CONFIGURATION_SPECIFIC_MPS_FLOAT16_NONFINITE_REFERENCE_OUTPUT_CAUSAL_OPERATION_UNRESOLVED",
    "NO_RETRY",
    "separately_authorized_pythia70m_attention_path_finiteness_canary_v1",
)


def build_reference_capture_v2_failure_review() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "status": "REFERENCE_CAPTURE_V2_FAILURE_PRESERVED_CAUSAL_PATH_NARROWED",
        "evidence_class": "PAYLOAD_FREE_OPERATIONAL_FAILURE_REVIEW",
        "claim_classification": (
            "configuration_specific_reference_failure_not_backend_equivalence_or_scientific_evidence"
        ),
        **{field: False for field in AUTHORITY_FIELDS},
        "failed_v2_binding": {
            "run_id": "pythia70m-reference-capture-v2-20260807-v1",
            "outcome_status": "FAIL_REFERENCE_CAPTURE_V2_OPERATIONAL",
            "failure_receipt_sha256": (
                "e6818426cdb693271dbf8b3cab4cbe14437e426271c28e63f179945f0b9a9c3a"
            ),
            "manifest_sha256": (
                "0faa7755d1d403ccb600441d2b777acba0390ccb53b8e406bad32c486340e224"
            ),
            "failure_stage": "reference_forward_and_materialization",
            "error_type": "ValueError",
            "sanity_errors": [
                "capture_nonfinite_values",
                "capture_exceeds_source_dtype_finite_range",
                "serialized_round_trip_identity_failed",
            ],
            "tokenizer_loaded": True,
            "model_loaded": True,
            "forward_pass_count": 8,
            "raw_capture_published": False,
            "automatic_retry_performed": False,
            "failed_package_immutable": True,
        },
        "prior_v1_binding": {
            "run_id": "pythia70m-adapter-stage-b-equivalence-20260806-v1",
            "failure_review_sha256": (
                "fb33e8c940103a5a510e5f5ba94973505de397bb36acd977bb8d3df4c5314f0e"
            ),
            "reference_manifest_sha256": (
                "b653ab09da4cfcc5fd59560cb2fdce9125771721bd23e308295dac33829edec1"
            ),
            "reference_hidden_state_sha256": (
                "76305e4956fc439d4513229bb9006631dd014cf65aeb1ca626b000415505b703"
            ),
            "observed_signature": {
                "finite_value_fraction": 1.0,
                "maximum_absolute_value": 4.2698853216161155e37,
                "unique_prompt_tensor_count": 2,
                "all_selected_layers_identical": True,
            },
            "synthetic_fused_transfer_defect_confirmed": True,
            "staged_transfer_is_sufficient_remediation": False,
        },
        "pinned_snapshot_static_audit": {
            "model_id": "EleutherAI/pythia-70m-deduped",
            "model_revision": "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c",
            "source_weight_sha256": (
                "3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd"
            ),
            "config_sha256": (
                "002050231a9b1ec3ac77aa6b9b3bbdc4d923f4068a7dd33b8da72a9bd6ad9a43"
            ),
            "tensor_count": 94,
            "element_count": 95592502,
            "float16_element_count": 70426678,
            "uint8_causal_mask_element_count": 25165824,
            "finite_non_mask_float16_element_count": 70426672,
            "expected_negative_infinity_masked_bias_scalar_count": 6,
            "unexpected_nonfinite_element_count": 0,
            "finite_float16_global_maximum_absolute_value": 65.375,
            "interpretation": (
                "The only nonfinite serialized values are six expected negative-infinity attention-mask bias scalars; the static audit does not support broad trainable-weight corruption."
            ),
        },
        "historical_mps_comparator": {
            "run_id": "cyclic_payload_78f4c9038a9be73e",
            "created_at": "2026-05-18T22:56:16.580018Z",
            "same_model_revision": True,
            "same_source_weight_sha256": True,
            "device": "mps",
            "requested_device": "auto",
            "model_dtype_resolution": "float16_from_config_torch_dtype_via_transformers_auto",
            "attention_implementation": "default_sdpa",
            "prompt_set_count": 18,
            "behavior_row_count": 424,
            "activation_tensor_count": 108,
            "activation_header_dtype": "F32_after_explicit_float_materialization",
            "activation_sha256": (
                "f18f161a32f77695be77886e4bcfa78c605b73b3291659e9834b82c54b454c56"
            ),
            "payload_run_summary_sha256": (
                "935a61a5bbcef0aad59b86322c7572615ef9eec1e2dd97ffff6bb00e08621f9e"
            ),
            "execution_plan_sha256": (
                "3df31894a67dcc18f9887a1aeb510611ebbcc03c372443aac79aa462e476a59f"
            ),
            "runtime": {
                "python": "3.12.13",
                "torch": "2.12.0",
                "transformers": "5.8.1",
                "numpy": "2.4.5",
                "safetensors": "0.7.0",
            },
            "aggregate_json_nonfinite_marker_scan_found": False,
            "raw_activation_values_read_for_this_review": False,
            "interpretation": (
                "This is a completed historical comparator with no nonfinite text markers in aggregate JSON, not a newly revalidated reference or a proof that every raw activation value is finite."
            ),
        },
        "configuration_comparison": {
            "shared": [
                "exact model identifier and revision",
                "exact source-weight digest",
                "MPS device",
                "float16 model dtype",
                "Python 3.12.13",
                "Torch 2.12.0",
                "Transformers 5.8.1",
                "NumPy 2.4.5",
                "Safetensors 0.7.0",
            ],
            "historical_comparator_path": {
                "attention": "default_sdpa",
                "batching": "one_batch_per_prompt_set",
                "use_cache": "model_default",
                "materialization": "float32_then_cpu",
            },
            "failed_reference_path": {
                "attention": "eager",
                "batching": "microbatch_size_1",
                "use_cache": False,
                "materialization": "cpu_then_float32_owned_copy",
            },
        },
        "causal_adjudication": {
            "status": (
                "CONFIRMED_CONFIGURATION_SPECIFIC_MPS_FLOAT16_NONFINITE_REFERENCE_OUTPUT_CAUSAL_OPERATION_UNRESOLVED"
            ),
            "confirmed": [
                "the v2 staged path completed all eight forwards before failing the full-array sanity gate",
                "the staged materialization repair did not prevent nonfinite output",
                "the exact static snapshot does not show unexpected nonfinite serialized weights",
                "a same-snapshot same-stack MPS float16 default-SDPA path completed historically",
                "both failed reference paths forced eager attention and microbatch size one",
            ],
            "not_established": [
                "the first layer or operation that produced a nonfinite value",
                "whether eager attention alone is causal",
                "whether microbatching or use-cache policy contributes",
                "whether every raw value in the historical comparator is finite",
                "backend equivalence",
                "model capacity or scientific pocket existence",
            ],
            "supersession": (
                "The v1 synthetic fused-transfer diagnosis remains valid for that expression but is insufficient as the complete cause of the reference failure."
            ),
        },
        "preservation_and_next_gate": {
            "v1_failure_rewrite_forbidden": True,
            "v2_failure_rewrite_forbidden": True,
            "same_contract_retry_forbidden": True,
            "next_eligible_action": (
                "separately_authorized_pythia70m_attention_path_finiteness_canary_v1"
            ),
            "next_action_requires_separate_authorization": True,
            "canary_scope": {
                "public_sentinel_count": 1,
                "arms": [
                    "cpu_float32_eager_control",
                    "mps_float16_sdpa",
                    "mps_float16_eager",
                ],
                "microbatch_size": 1,
                "use_cache": False,
                "maximum_forward_pass_count": 3,
                "output": "layerwise_finiteness_and_range_metadata_only",
                "reference_capture_publication": False,
                "automatic_retry": False,
            },
            "candidate_reference_capture_v3_authorized": False,
            "successful_canary_authorizes_stage_b": False,
            "successful_canary_authorizes_pythia12b": False,
        },
        "validation_boundary": {
            "contract_validation_reads_experiment_payloads": False,
            "contract_validation_loads_model_or_tokenizer": False,
            "contract_validation_uses_mps": False,
            "passing_validation_authorizes_execution": False,
        },
        "review_document_required_markers": list(REVIEW_DOCUMENT_MARKERS),
    }


def validate_reference_capture_v2_failure_review(
    contract: dict[str, Any], *, review_text: str
) -> dict[str, Any]:
    errors: list[str] = []
    if contract != build_reference_capture_v2_failure_review():
        errors.append("reference_capture_v2_failure_review_contract_mismatch")
    if contract.get("schema_version") != SCHEMA_VERSION:
        errors.append("reference_capture_v2_failure_review_schema_version_mismatch")
    for field in AUTHORITY_FIELDS:
        if contract.get(field) is not False:
            errors.append(f"reference_capture_v2_failure_review_must_not_set:{field}")
    missing_markers = [marker for marker in REVIEW_DOCUMENT_MARKERS if marker not in review_text]
    if missing_markers:
        errors.append("reference_capture_v2_failure_review_document_binding_mismatch")
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": errors,
        "status": contract.get("status"),
        "contract_canonical_sha256": canonical_json_sha256(contract),
        "review_document_bound": not missing_markers,
        "model_or_tokenizer_accessed": False,
        "experiment_payload_accessed": False,
        "mps_accessed": False,
        "same_contract_retry_authorized": False,
        "attention_path_canary_authorized": False,
        "scientific_claim_ready": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate the payload-free Pythia-70M reference-capture v2 failure review."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()
    contract = load_json_object(repo_root / CONTRACT_PATH)
    review_text = (repo_root / REVIEW_PATH).read_text(encoding="utf-8")
    emit_validation_result(
        validate_reference_capture_v2_failure_review(
            contract, review_text=review_text
        )
    )


if __name__ == "__main__":
    main()
