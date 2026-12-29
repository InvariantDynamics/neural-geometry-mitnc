# Pythia-70M reference-capture v3 contract

Date: 2026-08-09  
Status: `REFERENCE_CAPTURE_V3_CONTRACT_READY_RUNNER_NOT_IMPLEMENTED_EXECUTION_BLOCKED`  
Runner: `RUNNER_NOT_IMPLEMENTED`  
Execution: `REFERENCE_CAPTURE_V3_EXECUTION_NOT_AUTHORIZED`

## Goal

Freeze the smallest defensible successor design for producing a trustworthy
Pythia-70M Transformers reference after the preserved v1 and v2 capture
failures and the attention-path canary. This is contract design only.

## Evidence binding

The contract binds the canary failure review by canonical SHA-256
`89150b7bbff810a732c42062f2fc2654d8f257e96ffaaa73d26a8f257edd62a0`.
That review established a matched MPS-float16 attention-path differential:
SDPA remained finite while eager attention became all-NaN from hidden-state
index 4 onward. It did not prove the exact internal overflow operation.

## Candidate path

The frozen candidate is `MPS_FLOAT16_SDPA` against the pinned
`EleutherAI/pythia-70m-deduped` revision. It preserves the same eight public
sentinels, final-token observer semantics, layers `[0,3,6]`, and shape
`[8,3,512]` used by the adapter contract.

The runner may load the model once and perform at most eight forward passes,
one per sentinel. It must use evaluation mode, microbatch size one,
`use_cache=false`, no sampling, local files only, and the frozen runtime.

## Why v3 differs

V3 changes attention dispatch from the failed eager path to SDPA. It also
changes the evidence chain around materialization. `SOURCE_F16_WITNESS_REQUIRED`
means each selected MPS float16 vector must first pass source-dtype finiteness
and shape checks, then be copied to an owned CPU float16 witness without dtype
conversion. The candidate float32 reference is derived from that witness.

The runner must prove:

1. Every source vector is finite before dtype conversion.
2. The CPU float16 witness serializes and reloads byte-exactly.
3. Float16 to float32 to float16 is bitwise identical to the witness.
4. The float32 capture serializes and reloads exactly.
5. Prompt rows are unique and selected layers are not identical.

This prevents a finite-looking float32 file from concealing corruption that
already occurred in the model path, device transfer, or conversion.

## Ordered stop gates

The gate order is authority and asset binding, attempt/tokenization receipt,
source float16 numerics, materialization identity, structure/control sanity,
and atomic package publication. The first failing gate determines the frozen
outcome. Partial tensors can never be published as a success package.

Every attempt must write an attempt receipt before tokenizer or model load.
Every outcome is preserved with no same-contract retry and stops for a separate
result review.

## Artifact boundary

A future success package would live outside Git and include:

- `reference_capture_v3_attempt.json`
- `adapter_capture_manifest.json`
- `token_ids.i32le`
- `source_hidden_states.f16le`
- `hidden_states.f32le`
- `reference_capture_v3_receipt.json`
- `manifest.json`

A failure package would contain only the attempt receipt, failure receipt, and
manifest. Raw prompt text is never persisted.

## Non-goals

This contract does not implement a runner, load a tokenizer or model, access
MPS, perform a forward pass, write an output package, retry the canary, repair
the eager implementation, adjudicate backend equivalence, load Pythia-12B,
start RPC, execute the capacity jump, or establish neural-pocket evidence.

## Next gate

The next eligible slice is
`payload_free_guarded_reference_capture_v3_runner_implementation`. That slice
must implement the frozen gates and synthetic corruption controls but still
may not execute the runner. Runner validation does not confer execution
authority. A future one-shot would require a separate explicit authorization.

## Validation

Routine validation is contract-only and predecessor-bound:

```sh
uv run pytest \
  tests/test_reference_capture_v3_contract.py \
  tests/test_reference_capture_finiteness_canary_failure_review.py \
  tests/test_reference_capture_finiteness_canary.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-pythia70m-reference-capture-v3-contract --repo-root .
uv run python scripts/validate_stage.py reference-capture-v3-contract
```
