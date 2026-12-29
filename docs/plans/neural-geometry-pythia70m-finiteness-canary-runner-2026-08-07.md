# Pythia-70M attention-path finiteness canary runner

Date: 2026-08-07  
Status: `EXECUTED_RESULT_PRESERVED`  
Execution authority: `CONSUMED_NO_RETRY`

The one-shot completed on 2026-08-07 with
`CANARY_EAGER_PATH_DIFFERENTIAL_OBSERVED`. CPU float32 eager and MPS float16
SDPA were finite; MPS float16 eager became all-NaN from hidden-state index 4
through the logits. See
[`../reviews/pythia70m-finiteness-canary-failure-review-2026-08-07.md`](../reviews/pythia70m-finiteness-canary-failure-review-2026-08-07.md).

## Goal

Implement a minimal diagnostic capable of distinguishing an eager-attention
specific nonfinite path from a broader MPS float16 failure after the preserved
Pythia-70M reference-capture v2 failure.

## Boundary

The canary uses one public `ascii_pangram` sentinel, microbatch size one,
`use_cache=false`, and three ordered arms:

1. CPU float32 with eager attention.
2. MPS float16 with SDPA.
3. MPS float16 with eager attention.

The execution cap is three total forward passes. A failure in one arm does not
cause a retry; the runner may continue to the other distinct preregistered
arms. It writes only a token count and digest plus per-layer and final-logit
finiteness/range aggregates. It never persists prompt text, token IDs, logits,
hidden states, or raw tensor values.

## Non-goals

This runner does not:

- retry either failed reference capture;
- publish a replacement reference;
- execute or adjudicate Stage B backend equivalence;
- start RPC or issue a remote command;
- load Pythia-12B or execute the capacity jump;
- inspect scientific prompts or establish neural pockets, topology, or
  mechanism claims.

## Hypothesis and falsifiers

Candidate hypothesis: eager attention is a necessary contributor to the
observed MPS float16 nonfinite reference output.

The supporting pattern is finite CPU eager output, finite MPS SDPA output, and
nonfinite MPS eager output. The candidate is not supported if MPS SDPA is also
nonfinite, if MPS eager is finite, or if the CPU control is invalid.

## Frozen decision table

| CPU eager | MPS SDPA | MPS eager | Outcome |
| --- | --- | --- | --- |
| finite | finite | nonfinite | `CANARY_EAGER_PATH_DIFFERENTIAL_OBSERVED` |
| finite | nonfinite | nonfinite | `CANARY_MPS_FLOAT16_SHARED_NONFINITE` |
| finite | nonfinite | finite | `CANARY_SDPA_SPECIFIC_OR_ORDERING_ANOMALY` |
| finite | finite | finite | `CANARY_ALL_ARMS_FINITE_FULL_RUN_INTERACTION_UNRESOLVED` |
| nonfinite | any | any | `CANARY_CPU_CONTROL_INVALID` |
| any arm operational error | — | — | `FAIL_CANARY_OPERATIONAL` |

Every outcome requires a separate failure review before any successor capture
design. No result directly authorizes recapture, Stage B, Pythia-12B, or a
scientific claim.

## Artifact contract

An authorized run writes an atomic two-file package outside Git:

- `finiteness_canary_receipt.json`
- `manifest.json`

The receipt contains the exact model/runtime binding, token metadata, arm
configuration, per-layer and logits counts/ranges, operational errors if any,
and explicit false authority fields. The package validator verifies the exact
file set, SHA-256 and size binding, maximum forward count, adjudication, and
no-authority state.

## Validation path

Routine validation is synthetic and payload-free:

```sh
uv run pytest \
  tests/test_reference_capture_finiteness_canary.py \
  tests/test_reference_capture_v2_failure_review.py \
  tests/test_reference_capture_v2_runner.py \
  tests/test_reference_capture_remediation.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-pythia70m-finiteness-canary --repo-root .
uv run python scripts/validate_stage.py pythia70m-finiteness-canary
```

These commands do not inspect the model cache, import Transformers or Torch,
load a model or tokenizer, access MPS, or perform a forward pass.

## Consumed one-shot execution surface

The following command records the exact consumed execution. It is historical
provenance, not standing authority, and must not be run again:

```sh
uv run ng-run-pythia70m-finiteness-canary \
  --repo-root . \
  --model-snapshot $NG_LAB_ROOT/cache/huggingface/hub/models--EleutherAI--pythia-70m-deduped/snapshots/e93a9faa9c77e5d09219f6c868bfc7a1bd65593c \
  --output-dir $NG_LAB_ROOT/runs/pythia70m-attention-path-finiteness-canary-v1 \
  --authorize-pythia70m-attention-path-finiteness-canary-v1
```

The result is preserved at the documented output directory. The same contract
may not be retried automatically or manually under this authorization.

## Risks and rollback

The execution risk is bounded to three local forwards and three sequential
model loads. Memory is released between arms. The runner never mutates the v1
or v2 packages. Repository rollback is deletion of this versioned runner,
contract, tests, and documentation before publication; no experimental state
is created by validation.
