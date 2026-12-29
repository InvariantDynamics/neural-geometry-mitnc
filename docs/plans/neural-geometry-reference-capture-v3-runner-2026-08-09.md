# Pythia-70M Reference-Capture v3 Runner

Date: 2026-08-09

Status: `REFERENCE_CAPTURE_V3_RUNNER_READY_EXECUTION_BLOCKED`

## Scope

This slice implements the guarded runner and exact-package validator bound to
`neural_geometry_reference_capture_v3_contract_v1`. It does not execute the
capture, inspect a model cache, import Torch or Transformers during routine
validation, access MPS, or authorize any later experiment.

The runner uses the frozen Pythia-70M revision and eight public sentinels. The
real worker is constrained to one model load, eight single-prompt forwards,
MPS float16, SDPA attention, `use_cache=False`, and layers `[0,3,6]` at the
final non-padding token.

Injected test callbacks are provenance-separated from the live worker. Their
packages are marked synthetic-only, cannot claim consumed one-shot authority,
and cannot validate as live results. Package validation rejects symlinks and
manifest traversal before dereferencing files and returns structured invalid
reports for malformed JSON-valid shapes.

## Guard and attempt boundary

The required `--authorize-pythia70m-reference-capture-v3-v1` flag is checked
before path expansion or resolution, asset or cache inspection, output
creation, runtime validation, or model-library import. The outside-Git output
must be absent. After authorization and output staging, an attempt receipt is
written before tokenizer or model loading.

The flag is a one-shot execution gate, not standing authority. Routine
validation never supplies it.

## Materialization invariant

For every selected source vector, the worker records source-device shape,
float16 dtype, finiteness counts, NaN and infinity counts, and maximum absolute
value before dtype conversion. A passing vector is copied to an owned,
contiguous CPU float16 witness without dtype conversion. The float32 candidate
is created from that CPU witness.

Publication requires all of the following:

- exact source witness shape `[8,3,512]` and little-endian float16 bytes;
- exact float32 shape `[8,3,512]` and little-endian float32 bytes;
- value identity between the float32 candidate and the converted witness;
- bitwise identity after float32-to-float16 round trip;
- exact token-row coverage in frozen sentinel order;
- unique prompt rows and nonidentical selected layers;
- positive-control acceptance and rejection of all five frozen corruptions.

## Atomic packages

A success package contains exactly seven files: the attempt, adapter manifest,
int32 token file, float16 source witness, float32 candidate, success receipt,
and package manifest. A failure package contains exactly the attempt, bounded
failure receipt, and package manifest. File SHA-256 and byte sizes are verified
before atomic publication. Raw prompt text and raw exception detail are not
persisted. Partial tensors are removed before failure publication.

Every outcome stops for a separately versioned result review. Automatic retry,
same-contract retry, Stage B equivalence, candidate recapture, RPC control,
Pythia-12B load, capacity-jump execution, and scientific claims remain false.

## Payload-free validation

```sh
uv run pytest \
  tests/test_reference_capture_v3_runner.py \
  tests/test_reference_capture_v3_contract.py \
  tests/test_reference_capture_finiteness_canary_failure_review.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-pythia70m-reference-capture-v3-runner --repo-root .
uv run python scripts/validate_stage.py reference-capture-v3-runner
```

These commands are software conformance only. They include malformed-shape,
symlink, traversal, and cross-artifact provenance rejection. They do not
inspect or load a model, perform inference, write a real capture, validate
backend equivalence, resolve the eager-attention failure mechanism, or produce
scientific evidence.

## Separately gated future command

The following command shape is documented for a future explicit one-shot
authorization. It is not part of routine validation and is not authorized by
this implementation slice. Do not grant that authorization until a versioned
byte-level snapshot attestation binds the exact config, tokenizer, and weight
assets; the current validator hashes the weight but checks the remaining
required files only for presence.

```sh
uv run ng-run-pythia70m-reference-capture-v3 \
  --repo-root . \
  --model-snapshot /outside-git/model-snapshot/e93a9faa9c77e5d09219f6c868bfc7a1bd65593c \
  --output-dir /outside-git/pythia70m-reference-capture-v3-20260809-v1 \
  --authorize-pythia70m-reference-capture-v3-v1
```
