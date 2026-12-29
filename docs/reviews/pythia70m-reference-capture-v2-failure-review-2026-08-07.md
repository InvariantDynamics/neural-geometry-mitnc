# Pythia-70M reference-capture v2 failure review

Date: 2026-08-07  
Disposition: `REFERENCE_CAPTURE_V2_FAILURE_PRESERVED_CAUSAL_PATH_NARROWED`  
Retry disposition: `NO_RETRY`

## Executive conclusion

The authorized Pythia-70M reference-capture v2 one-shot is a preserved
operational failure: `FAIL_REFERENCE_CAPTURE_V2_OPERATIONAL`. The tokenizer
and model loaded, and all eight intended forward passes completed. The repaired
staged MPS-to-CPU materialization then produced a full array that failed the
prepublication finiteness, binary16-range, and serialized-identity checks. No
raw reference capture was published.

The narrow adjudication is
`CONFIRMED_CONFIGURATION_SPECIFIC_MPS_FLOAT16_NONFINITE_REFERENCE_OUTPUT_CAUSAL_OPERATION_UNRESOLVED`.
This does not mean Pythia-70M is too large, that MPS generally cannot run it, or
that the static model snapshot is corrupt. It means the exact float16 MPS
reference configuration remains invalid, with the first causal operation not
yet isolated.

The v1 fused-transfer defect remains a valid synthetic finding, but v2 proves
that separating device transfer from dtype conversion was not a sufficient
remediation for the model-facing reference path. There is no recapture, Stage B,
RPC, Pythia-12B, capacity-jump, or scientific authority in this review.

## Exact v2 binding

| Field | Frozen value |
| --- | --- |
| Run ID | `pythia70m-reference-capture-v2-20260807-v1` |
| Failure receipt SHA-256 | `e6818426cdb693271dbf8b3cab4cbe14437e426271c28e63f179945f0b9a9c3a` |
| Manifest SHA-256 | `0faa7755d1d403ccb600441d2b777acba0390ccb53b8e406bad32c486340e224` |
| Failure stage | `reference_forward_and_materialization` |
| Forward passes | `8` |
| Raw capture published | `false` |

The frozen sanity errors were:

- `capture_nonfinite_values`
- `capture_exceeds_source_dtype_finite_range`
- `serialized_round_trip_identity_failed`

The last error is expected when NaNs are present because exact array equality
does not consider NaN equal to itself. It is not an independent explanation of
the failure.

## What static inspection ruled down

The pinned `model.safetensors` digest remains
`3da388330e4549156d76b58d6d268c63cd005e9336b4f4d2d378421e7b7a33fd`.
A CPU-only safetensors audit found 94 tensors and 95,592,502 serialized
elements. Of 70,426,678 float16 elements, the only nonfinite values were the
six expected scalar `attention.masked_bias` values set to negative infinity.
The remaining 70,426,672 float16 values were finite, with maximum absolute
value 65.375. The 25,165,824 uint8 elements were six binary causal masks.

This makes broad serialized-weight corruption unsupported. It does not prove
that every runtime operation is numerically valid.

## Historical comparator

The same pinned revision previously completed the larger historical MPS run
`cyclic_payload_78f4c9038a9be73e` across 18 prompt sets and 424 behavior rows.
Its environment receipt records Python 3.12.13, Torch 2.12.0, Transformers
5.8.1, NumPy 2.4.5, and Safetensors 0.7.0—the same package versions as v2. Its
activation artifact is bound by SHA-256
`f18f161a32f77695be77886e4bcfa78c605b73b3291659e9834b82c54b454c56`.

This review did not read those raw activation values. It inspected only the
safetensors header and aggregate JSON metadata; the 108 persisted activation
tensors are F32 after the runner's explicit float materialization, and the
aggregate JSON contains no textual NaN or Infinity markers. The historical run
is therefore a useful completed comparator, not a newly revalidated reference.

The important configuration difference is attention dispatch. Under the
installed Transformers implementation, GPT-NeoX defaults to SDPA when no
attention implementation is requested. The historical runner used that
default. Both failed reference paths explicitly selected eager attention,
float16 MPS, microbatch size one, and `use_cache=false`. Batching and cache
policy also differ, so eager attention cannot yet be named as the sole cause.

## Adjudication

Confirmed:

- the v2 package is a valid preserved operational failure;
- staged materialization did not prevent nonfinite output;
- unexpected static nonfinite weights are not present;
- the same model, revision, weight digest, software stack, MPS device, and
  float16 dtype have a completed historical default-SDPA comparator;
- eager attention plus the reference-run shape is the narrowed failure
  envelope shared by v1 and v2.

Not established:

- the first layer or operation producing a nonfinite value;
- whether eager attention alone is causal;
- whether microbatch size or cache policy contributes;
- raw-value validity of every historical comparator tensor;
- backend equivalence, model-capacity adequacy, or pocket existence.

## Next gate

The smallest defensible next slice is
`separately_authorized_pythia70m_attention_path_finiteness_canary_v1`. It would
use one public sentinel and at most three forward passes:

1. CPU float32 eager control.
2. MPS float16 SDPA.
3. MPS float16 eager.

All arms would hold microbatch size one and `use_cache=false`, emit only
layerwise finiteness/range metadata, publish no reference capture, and permit
no automatic retry. This review defines that gate but does not authorize or
execute it. A passing canary would not authorize Stage B or Pythia-12B.

## Validation boundary

Routine validation compares the frozen contract and this document. It reads no
experiment payload, imports no model library, loads no model or tokenizer, and
uses no MPS device:

```sh
uv run pytest \
  tests/test_reference_capture_v2_failure_review.py \
  tests/test_reference_capture_v2_runner.py \
  tests/test_reference_capture_remediation.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-pythia70m-reference-capture-v2-failure-review --repo-root .
uv run python scripts/validate_stage.py reference-capture-v2-failure-review
```
