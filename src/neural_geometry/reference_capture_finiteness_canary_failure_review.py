from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.reference_capture_finiteness_canary import (
    CONTRACT_PATH as CANARY_CONTRACT_PATH,
    build_finiteness_canary_runner_contract,
)


SCHEMA_VERSION = "sno.neural_geometry_pythia70m_finiteness_canary_failure_review.v1"
VALIDATION_SCHEMA_VERSION = (
    "sno.neural_geometry_pythia70m_finiteness_canary_failure_review_validation.v1"
)
CONTRACT_ID = "neural_geometry_pythia70m_finiteness_canary_failure_review_v1"
CONTRACT_PATH = Path(
    "protocols/measurement_contracts/"
    "neural_geometry_pythia70m_finiteness_canary_failure_review_v1.json"
)
REVIEW_PATH = Path(
    "docs/reviews/pythia70m-finiteness-canary-failure-review-2026-08-07.md"
)
CANARY_CONTRACT_CANONICAL_SHA256 = (
    "961351987a564e756172cd4befbda33a5012dd675376da7380fc76f7585fcbd9"
)
CANARY_RECEIPT_SHA256 = (
    "1754abee54b2863197ce20b9483eff9241cb8e31573c5318ecf782fd27ac3aad"
)
CANARY_MANIFEST_SHA256 = (
    "209dd98449932de5e410b738795e269467b7a9474ec024fc46cb5a2f04a9e03c"
)

AUTHORITY_FIELDS = (
    "same_canary_retry_authorized",
    "reference_capture_v3_execution_authorized",
    "reference_recapture_authorized",
    "stage_b_equivalence_authorized",
    "candidate_recapture_authorized",
    "rpc_listener_or_remote_command_authorized",
    "pythia12b_load_authorized",
    "capacity_jump_execution_authorized",
    "scientific_claim_ready",
)

REVIEW_DOCUMENT_MARKERS = (
    "CANARY_EAGER_PATH_DIFFERENTIAL_OBSERVED",
    CANARY_RECEIPT_SHA256,
    "CONFIRMED_MPS_FLOAT16_EAGER_ATTENTION_FINITE_TO_NONFINITE_PATH_DIFFERENTIAL_INTERNAL_OPERATION_UNRESOLVED",
    "THE_CANARY_SUCCEEDED_THE_EAGER_ARM_FAILED_FINITENESS",
    "NO_RETRY",
    "payload_free_reference_capture_v3_contract_design",
)


def build_finiteness_canary_failure_review() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "contract_id": CONTRACT_ID,
        "status": "FINITENESS_CANARY_RESULT_PRESERVED_EAGER_MPS_FLOAT16_PATH_LOCALIZED",
        "evidence_class": "METADATA_ONLY_NUMERICAL_FAILURE_REVIEW",
        "claim_classification": (
            "single_sentinel_attention_path_finiteness_differential_not_internal_mechanism_reference_validity_or_scientific_evidence"
        ),
        **{field: False for field in AUTHORITY_FIELDS},
        "canary_contract_binding": {
            "path": str(CANARY_CONTRACT_PATH),
            "canonical_sha256": CANARY_CONTRACT_CANONICAL_SHA256,
        },
        "executed_canary_binding": {
            "artifact_uri": (
                "lab://neural-geometry-lab/runs/"
                "pythia70m-attention-path-finiteness-canary-v1"
            ),
            "run_id": "pythia70m-attention-path-finiteness-canary-v1",
            "outcome_status": "CANARY_EAGER_PATH_DIFFERENTIAL_OBSERVED",
            "receipt_sha256": CANARY_RECEIPT_SHA256,
            "receipt_size_bytes": 14271,
            "manifest_sha256": CANARY_MANIFEST_SHA256,
            "manifest_size_bytes": 592,
            "started_utc": "2026-08-07T21:31:52.402755Z",
            "ended_utc": "2026-08-07T21:31:56.796251Z",
            "public_sentinel_id": "ascii_pangram",
            "token_count": 10,
            "model_load_count": 3,
            "forward_pass_count": 3,
            "package_validation_valid": True,
            "package_validation_errors": [],
            "raw_prompt_text_read_for_review": False,
            "token_ids_read_for_review": False,
            "raw_tensor_values_read_for_review": False,
        },
        "arm_observations": [
            {
                "arm_id": "cpu_float32_eager_control",
                "device": "cpu",
                "dtype": "float32",
                "attention_implementation": "eager",
                "status": "COMPLETE",
                "all_observed_tensors_finite": True,
                "hidden_state_nonfinite_counts": [0, 0, 0, 0, 0, 0, 0],
                "logits_nonfinite_count": 0,
            },
            {
                "arm_id": "mps_float16_sdpa",
                "device": "mps",
                "dtype": "float16",
                "attention_implementation": "sdpa",
                "status": "COMPLETE",
                "all_observed_tensors_finite": True,
                "hidden_state_nonfinite_counts": [0, 0, 0, 0, 0, 0, 0],
                "logits_nonfinite_count": 0,
            },
            {
                "arm_id": "mps_float16_eager",
                "device": "mps",
                "dtype": "float16",
                "attention_implementation": "eager",
                "status": "COMPLETE",
                "all_observed_tensors_finite": False,
                "first_nonfinite_hidden_state_index": 4,
                "hidden_state_nonfinite_counts": [0, 0, 0, 0, 512, 512, 512],
                "hidden_state_nan_counts": [0, 0, 0, 0, 512, 512, 512],
                "hidden_state_infinity_counts": [0, 0, 0, 0, 0, 0, 0],
                "logits_element_count": 50304,
                "logits_nonfinite_count": 50304,
                "logits_nan_count": 50304,
                "logits_infinity_count": 0,
            },
        ],
        "plain_language_adjudication": {
            "experiment_status": "THE_CANARY_SUCCEEDED_THE_EAGER_ARM_FAILED_FINITENESS",
            "failure_type": "NUMERICAL_PATH_FAILURE_NOT_MODEL_LOAD_OR_MEMORY_FAILURE",
            "summary": (
                "The model loaded and completed all three forward passes. On MPS float16, SDPA stayed finite while eager attention became entirely NaN from hidden-state index 4 onward."
            ),
            "not_the_failure": [
                "model too large for available memory",
                "model or tokenizer load failure",
                "general inability to execute Pythia-70M on MPS float16",
                "Thunderbolt or dual-Mac connectivity failure",
                "evidence about neural pockets or model-capacity adequacy",
            ],
        },
        "causal_adjudication": {
            "status": (
                "CONFIRMED_MPS_FLOAT16_EAGER_ATTENTION_FINITE_TO_NONFINITE_PATH_DIFFERENTIAL_INTERNAL_OPERATION_UNRESOLVED"
            ),
            "confirmed": [
                "both MPS arms used the same model, revision, weights, prompt, tokenization, float16 dtype, microbatch size, and use-cache policy",
                "changing MPS attention dispatch from SDPA to eager changed the observed outcome from fully finite to nonfinite",
                "the MPS eager arm remained finite through hidden-state index 3",
                "all 512 observed values at hidden-state indices 4, 5, and 6 were NaN",
                "all 50,304 final logits in the MPS eager arm were NaN",
                "the CPU float32 eager control and MPS float16 SDPA arm were fully finite",
            ],
            "inference": (
                "Eager attention is a necessary contributor to the observed numerical failure in this exact MPS float16 canary configuration."
            ),
            "not_established": [
                "the internal eager-attention operation that first generated a NaN",
                "whether the fault begins in attention scores, masking, softmax, matrix multiplication, a residual path, or another fused or unfused operation",
                "whether eager attention fails for other prompts, sequence lengths, model sizes, package versions, or macOS releases",
                "vector equivalence between CPU float32 and MPS float16 SDPA",
                "scientific validity of an SDPA reference capture",
                "whether the v1 extreme finite corruption and v2 NaN failure share one complete mechanism",
                "model-capacity adequacy or neural-pocket existence",
            ],
        },
        "implementation_path_analysis": {
            "installed_transformers_version": "5.8.1",
            "gpt_neox_eager_sequence": [
                "materialize query-key transpose matrix multiplication in query dtype",
                "multiply the materialized attention scores by the head-dimension scale",
                "add the attention mask",
                "compute softmax with float32 accumulation and cast probabilities back to query dtype",
                "materialize attention-probability by value matrix multiplication",
            ],
            "gpt_neox_sdpa_sequence": (
                "dispatch query, key, value, mask, and scale together to torch scaled_dot_product_attention"
            ),
            "model_shape_context": {
                "hidden_size": 512,
                "attention_head_count": 8,
                "head_size": 64,
                "attention_scale": 0.125,
                "hidden_layer_count": 6,
                "first_affected_transformer_block_zero_based": 3,
            },
            "leading_hypothesis": (
                "The eager float16 query-key matrix multiplication may overflow before its result is scaled or promoted for float32 softmax; an infinite score combined with a negative-infinity mask can produce NaN, which then propagates through attention output, the residual stream, later blocks, and logits."
            ),
            "why_sdpa_is_a_control": (
                "The SDPA path receives the scale and mask inside one backend operation and remained finite under the otherwise-matched MPS arm."
            ),
            "hypothesis_status": "CODE_GROUNDED_NOT_INTERMEDIATE_TENSOR_CONFIRMED",
            "direct_intermediate_instrumentation_performed": False,
            "alternative_unresolved_sites": [
                "mask addition",
                "softmax or probability cast back to float16",
                "attention-probability by value matrix multiplication",
                "attention output projection",
                "parallel residual combination",
            ],
        },
        "preservation_and_next_gate": {
            "canary_package_immutable": True,
            "same_canary_retry_forbidden": True,
            "next_eligible_action": "payload_free_reference_capture_v3_contract_design",
            "next_action_requires_model_execution": False,
            "reference_capture_v3_design_constraints": [
                "use the pinned Pythia-70M revision and source-weight digest",
                "select MPS float16 SDPA rather than the failed eager path",
                "freeze source-dtype finiteness checks before materialization",
                "freeze binary16 range checks and serialized round-trip checks",
                "freeze prompt-diversity and layer-nonidentity controls",
                "require an exact outside-Git atomic package and manifest",
                "require separate execution authority after contract validation",
            ],
            "reference_capture_v3_execution_authorized": False,
            "successful_reference_capture_would_authorize_stage_b": False,
            "successful_reference_capture_would_authorize_pythia12b": False,
        },
        "validation_boundary": {
            "contract_validation_reads_canary_package": False,
            "contract_validation_reads_raw_experiment_payloads": False,
            "contract_validation_loads_model_or_tokenizer": False,
            "contract_validation_uses_mps": False,
            "contract_validation_performs_forward_pass": False,
            "passing_validation_authorizes_execution": False,
        },
        "review_document_required_markers": list(REVIEW_DOCUMENT_MARKERS),
    }


def validate_finiteness_canary_failure_review(
    contract: dict[str, Any], *, review_text: str, canary_contract: dict[str, Any]
) -> dict[str, Any]:
    errors: list[str] = []
    if contract != build_finiteness_canary_failure_review():
        errors.append("finiteness_canary_failure_review_contract_mismatch")
    if contract.get("schema_version") != SCHEMA_VERSION:
        errors.append("finiteness_canary_failure_review_schema_version_mismatch")
    if canary_contract != build_finiteness_canary_runner_contract():
        errors.append("finiteness_canary_failure_review_canary_contract_mismatch")
    if canonical_json_sha256(canary_contract) != CANARY_CONTRACT_CANONICAL_SHA256:
        errors.append("finiteness_canary_failure_review_canary_contract_digest_mismatch")
    for field in AUTHORITY_FIELDS:
        if contract.get(field) is not False:
            errors.append(f"finiteness_canary_failure_review_must_not_set:{field}")
    missing_markers = [marker for marker in REVIEW_DOCUMENT_MARKERS if marker not in review_text]
    if missing_markers:
        errors.append("finiteness_canary_failure_review_document_binding_mismatch")
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": errors,
        "status": contract.get("status"),
        "causal_status": contract.get("causal_adjudication", {}).get("status"),
        "contract_canonical_sha256": canonical_json_sha256(contract),
        "review_document_bound": not missing_markers,
        "canary_package_read": False,
        "raw_experiment_payload_accessed": False,
        "model_or_tokenizer_accessed": False,
        "mps_accessed": False,
        "forward_pass_performed": False,
        "same_canary_retry_authorized": False,
        "reference_capture_v3_execution_authorized": False,
        "scientific_claim_ready": False,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Validate the payload-free Pythia-70M finiteness-canary failure review."
    )
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    args = parser.parse_args()
    repo_root = args.repo_root.resolve()
    emit_validation_result(
        validate_finiteness_canary_failure_review(
            load_json_object(repo_root / CONTRACT_PATH),
            review_text=(repo_root / REVIEW_PATH).read_text(encoding="utf-8"),
            canary_contract=load_json_object(repo_root / CANARY_CONTRACT_PATH),
        )
    )


if __name__ == "__main__":
    main()
