# Pythia-70M Reference-Capture v2 Runner

Date: 2026-08-07

## Goal

Provide a reviewable, fail-closed execution surface for the separately
authorized Pythia-70M reference recapture v2 without consuming that one-shot
during implementation or validation.

## Boundary

The runner binds the exact local Pythia-70M snapshot, eight public sentinels,
layers `[0, 3, 6]`, the repaired MPS materialization helper, the capture sanity
gate, and atomic success-or-failure package publication.

## Non-goals

- No reference capture or model forward pass during routine validation.
- No reuse or mutation of the failed v1 reference capture.
- No llama.cpp candidate recapture.
- No Stage B evaluation, RPC, remote command, second-Mac action, Pythia-12B
  load, capacity-jump execution, or scientific execution.

## Assumptions

- The exact local snapshot remains available at revision
  `e93a9faa9c77e5d09219f6c868bfc7a1bd65593c`.
- Its `model.safetensors` SHA-256 remains
  `3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd`.
- Execution uses the frozen Python, NumPy, Torch, and Transformers versions.

## Evidence class

`REFERENCE_CAPTURE_RUNNER_SOFTWARE_CONFORMANCE`. Passing validation establishes
only contract, guard, synthetic sanity, and package behavior. It does not
establish a valid reference capture or backend equivalence.

## Execution contract

The authorization check precedes path resolution, model-cache access, output
creation, and model-library imports. Once separately authorized, the runner:

1. validates the frozen runtime and local snapshot digest;
2. loads the tokenizer and Pythia-70M snapshot locally;
3. performs exactly eight eager MPS forward passes, one per public sentinel;
4. materializes layers 0, 3, and 6 through staged CPU transfer, CPU float32
   conversion, and an owned NumPy copy;
5. applies the frozen sanity gates before publishing success; and
6. atomically publishes either a passing capture package or a failure package.

Any authorized failure records its stage, model/tokenizer state, completed
forward-pass count, and `same_contract_retry_authorized: false`. It is never
published as a successful capture.

## Validation path

```sh
uv run pytest \
  tests/test_reference_capture_v2_runner.py \
  tests/test_reference_capture_remediation.py \
  tests/test_llama_cpp_tomography_adapter_runner.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-pythia70m-reference-capture-v2 --repo-root .
uv run python scripts/validate_stage.py reference-capture-v2-runner
```

These commands are synthetic and payload-free. They do not access the model
cache, MPS, tokenizer, or model.

## Separately authorized command

The following command is documented for the next gate but is not authorized or
executed by this plan:

```sh
uv run ng-run-pythia70m-reference-capture-v2 \
  --repo-root . \
  --model-snapshot $NG_LAB_ROOT/cache/huggingface/hub/models--EleutherAI--pythia-70m-deduped/snapshots/e93a9faa9c77e5d09219f6c868bfc7a1bd65593c \
  --output-dir $NG_LAB_ROOT/runs/pythia70m-reference-capture-v2-20260807-v1 \
  --authorize-pythia70m-reference-capture-v2
```

The flag is not standing authority. The output directory must be absent.

## Validation and interpretation

A successful package means the repaired reference passed operational capture
sanity. It does not authorize Stage B evaluation. A later Stage B evaluation
may use the preserved single-host llama.cpp capture only under separate
authorization.

## Risks and rollback

- Runtime drift causes a preserved operational failure rather than an implicit
  environment change.
- A sanity failure consumes the authorized attempt and is preserved; there is
  no automatic retry.
- The runner and contract can be reverted, but all authorized output packages
  remain immutable outside Git.
