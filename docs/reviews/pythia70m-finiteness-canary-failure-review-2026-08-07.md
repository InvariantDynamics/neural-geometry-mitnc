# Pythia-70M attention-path finiteness canary failure review

Date: 2026-08-07  
Disposition: `FINITENESS_CANARY_RESULT_PRESERVED_EAGER_MPS_FLOAT16_PATH_LOCALIZED`  
Retry disposition: `NO_RETRY`

## Executive conclusion

The canary itself succeeded: all three preregistered arms loaded the model and
completed one forward pass. The numerical output of one arm failed its
finiteness requirement. In compact form:
`THE_CANARY_SUCCEEDED_THE_EAGER_ARM_FAILED_FINITENESS`.

The CPU float32 eager control was finite. The MPS float16 SDPA arm was finite.
The MPS float16 eager arm was finite through hidden-state index 3, then all 512
measured values at hidden-state indices 4, 5, and 6 became NaN. All 50,304 final
logits were also NaN. The frozen outcome is
`CANARY_EAGER_PATH_DIFFERENTIAL_OBSERVED`.

This is not a memory-capacity failure, model-load failure, Thunderbolt failure,
or evidence that Pythia-70M is intrinsically corrupt. The same pinned model
completed the CPU control and the MPS SDPA arm. The failure is a numerical
instability specific to the tested MPS-float16 eager-attention path.

## Exact source binding

| Field | Frozen value |
| --- | --- |
| Run ID | `pythia70m-attention-path-finiteness-canary-v1` |
| Receipt SHA-256 | `1754abee54b2863197ce20b9483eff9241cb8e31573c5318ecf782fd27ac3aad` |
| Manifest SHA-256 | `209dd98449932de5e410b738795e269467b7a9474ec024fc46cb5a2f04a9e03c` |
| Model loads | `3` |
| Forward passes | `3` |
| Public sentinel | `ascii_pangram` |
| Token count | `10` |
| Package validation | `valid`, no errors |

The source package is metadata-only. This review read aggregate counts and
ranges; it did not read prompt text, token IDs, hidden-state vectors, logits, or
raw tensor values.

## What actually failed

All three arms report `COMPLETE`, so there was no process crash or operational
exception. “Failure” means the eager MPS arm produced invalid numbers:

| Arm | Hidden-state result | Logits result |
| --- | --- | --- |
| CPU float32 eager | all finite | all 50,304 finite |
| MPS float16 SDPA | all finite | all 50,304 finite |
| MPS float16 eager | indices 0–3 finite; indices 4–6 each contain 512 NaNs | all 50,304 NaN |

NaN means “not a number.” Once all measured values become NaN, downstream
geometry, distances, similarity, topology, and model-output comparisons are
undefined. Converting those values to float32 or copying them to CPU cannot
repair them because the invalid values already exist upstream.

## Causal adjudication

The bounded status is
`CONFIRMED_MPS_FLOAT16_EAGER_ATTENTION_FINITE_TO_NONFINITE_PATH_DIFFERENTIAL_INTERNAL_OPERATION_UNRESOLVED`.

The two MPS arms held the model, revision, weights, prompt, tokenization,
float16 dtype, microbatch size, and `use_cache=false` constant. Their only
preregistered difference was attention dispatch. SDPA remained finite; eager
became nonfinite. Therefore eager attention is a necessary contributor to this
exact observed failure.

What is not yet established is the internal operation that first creates the
NaN. Aggregate hidden-state summaries cannot distinguish attention-score
formation, mask application, softmax, matrix multiplication, residual
addition, or another unfused operation inside the block that produces
hidden-state index 4. Nor does one sentinel establish behavior across prompts,
sequence lengths, larger models, Torch versions, or macOS releases.

## Leading spill hypothesis

Static inspection of the installed Transformers 5.8.1 GPT-NeoX implementation
provides a plausible sequence. The eager path explicitly materializes the
query-key transpose matrix multiplication in the query dtype, multiplies those
scores by the head-size scale, adds the attention mask, and only then computes
softmax with float32 accumulation. The resulting probabilities are cast back
to the query dtype before their matrix multiplication with the value tensor.

For this model, each of eight attention heads has width 64 and the attention
scale is 0.125. The leading hypothesis is that the eager float16 query-key dot
product overflows before the scale or float32 softmax can stabilize it. An
infinite score combined with a negative-infinity masked position can produce
NaN; the attention/value product, output projection, parallel residual path,
later blocks, and logits can then propagate the invalid values. Hidden-state
index 4 is the output of zero-based transformer block 3, the fourth of six
blocks.

The SDPA path instead passes query, key, value, mask, and scale together to
`scaled_dot_product_attention`, leaving the backend room to reorder or fuse the
calculation. It remained finite in the matched canary arm.

This explanation is `CODE_GROUNDED_NOT_INTERMEDIATE_TENSOR_CONFIRMED`. We did
not instrument query, key, raw score, masked score, probability, or attention
output tensors. The overflow-and-mask cascade is therefore the leading
falsifiable mechanism, not a confirmed operation-level root cause. Other sites
such as the probability/value multiplication, output projection, or parallel
residual combination remain possible until separately instrumented.

The canary also does not establish vector equivalence between CPU float32 and
MPS float16 SDPA. “Finite” means numerically usable, not necessarily identical
or scientifically valid.

## Relationship to the earlier captures

The v2 reference capture forced eager attention and produced nonfinite output.
This canary reproduces that failure envelope at much smaller scope while the
otherwise-matched MPS SDPA path stays finite. That materially narrows the v2
failure.

The older v1 reference contained extreme but finite values rather than this
all-NaN signature. The evidence does not yet prove that the v1 corruption and
v2 failure have one complete internal mechanism. Both remain preserved.

## Next gate

The next eligible slice is
`payload_free_reference_capture_v3_contract_design`. It may design a candidate
reference path using the pinned Pythia-70M snapshot with MPS float16 SDPA and
must freeze source-dtype finiteness, binary16-range, serialized round-trip,
prompt-diversity, and layer-nonidentity checks before any execution request.

This review does not authorize reference-capture v3 execution, Stage B, a
canary retry, Pythia-12B, RPC, capacity-jump execution, or scientific claims.
A future v3 execution would require its own explicit one-shot authorization.

## Validation boundary

Routine validation compares the frozen review contract, canary contract, and
this document. It does not read the canary package, import model libraries,
load a model or tokenizer, use MPS, or perform a forward pass:

```sh
uv run pytest \
  tests/test_reference_capture_finiteness_canary_failure_review.py \
  tests/test_reference_capture_finiteness_canary.py \
  tests/test_reference_capture_v2_failure_review.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-pythia70m-finiteness-canary-failure-review --repo-root .
uv run python scripts/validate_stage.py pythia70m-finiteness-canary-failure-review
```
