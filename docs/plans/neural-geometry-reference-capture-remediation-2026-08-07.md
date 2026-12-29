# Pythia-70M Reference-Capture Remediation

Date: 2026-08-07

## Goal

Prevent the corrupt Transformers/MPS reference tensor observed in
`pythia70m-adapter-stage-b-equivalence-20260806-v1` from being finalized or
used in another backend-equivalence decision, while preserving the failed run
unchanged.

## Boundary

This slice uses the preserved capture and deterministic synthetic tensors to
diagnose and repair host materialization. It adds a safe materialization helper,
float64 diagnostic arithmetic, and fail-closed prepublication sanity gates.

## Non-goals

- No Pythia model or tokenizer load.
- No new model forward pass or reference recapture.
- No candidate recapture, RPC listener, remote command, or second-Mac action.
- No Pythia-12B or capacity-jump execution.
- No backend-equivalence or scientific adjudication.
- No rewrite of the failed reference, candidate, or Stage B packages.

## Assumptions

- The preserved manifest and payload digests identify the failed run exactly.
- The reference source tensor was finite `float16` on MPS before host
  materialization.
- The eight public sentinels and layers 0, 3, and 6 should not collapse to
  byte-identical prompt or layer rows in a valid capture.

## Evidence class

`PAYLOAD_FREE_OPERATIONAL_REMEDIATION`. The synthetic controls establish a
defect in the exact current-runtime materialization expression; they do not
establish a general PyTorch defect, model correctness, llama.cpp equivalence,
latent geometry, or scientific evidence.

## Finding

On macOS 26.5.2 with Torch 2.12.0, the exact capture expression that combined
an indexed MPS-view device transfer with a dtype conversion reproduced the
failed capture's structural signature using a deterministic non-model tensor:
only two unique prompt tensors remained instead of eight. The staged operation
below retained exact identity:

```python
tensor.detach().cpu().to(dtype=torch.float32).numpy().copy()
```

The fused operation is forbidden for this capture path:

```python
tensor.detach().to(device="cpu", dtype=torch.float32).numpy()
```

The result localizes the failure to the reference host-materialization path in
this runtime. It rules out the raw binary writer as the sole mechanism and does
not adjudicate the Pythia forward pass or llama.cpp backend.

## Fail-closed gates

Before capture finalization, the runner requires:

- exact `[8, 3, 512]` reference shape;
- all values finite;
- maximum absolute value no greater than `65504`, the maximum finite binary16
  source value;
- eight unique prompt tensors;
- no prompt whose three observed layers are all byte-identical;
- exact float32 serialization round trip; and
- rejection of the wrong-layer mapping control.

The gate is an operational corruption check, not an equivalence threshold. A
passing gate does not authorize equivalence evaluation, a 12B load, or a
scientific claim.

## Validation path

```sh
uv run pytest \
  tests/test_reference_capture_remediation.py \
  tests/test_llama_cpp_tomography_adapter_runner.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-reference-capture-remediation --repo-root .
uv run python scripts/validate_stage.py reference-capture-remediation
```

Routine validation reads no experiment payload, loads no model or tokenizer,
and does not access MPS. The live synthetic MPS control was a bounded diagnostic
performed during the failure review, not a recurring validation step.

## Risks and rollback

- The causal claim is intentionally limited to this runtime and expression.
- Structural uniqueness gates could reject an unusual but valid future model;
  such a rejection remains operationally safer than publishing an
  untrustworthy reference and must be reviewed under a new contract.
- Revert the new helper and validator if superseded, but never modify or delete
  the preserved failed packages.

## Next gate

The next eligible action is a separately authorized, one-shot Pythia-70M
reference recapture v2 using the staged helper. Candidate recapture is not
required. A valid new reference would still require a separate authorization
before any equivalence evaluation.
