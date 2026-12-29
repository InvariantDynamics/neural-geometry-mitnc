# Inkling-2-Mini module-tap observer contract design

Date: 2026-12-27
Status: `SOFTWARE_IMPLEMENTED_ONE_SHOT_EXECUTED_SUCCEEDED_NO_RETRY`
One-shot outcome: run `pythia410m-inkling2-mini-module-tap-capture-20261227-v1`
succeeded; package `inkling2-module-tap-capture-2a7d4f41-a562-4dfd-9c05-f28b7a0745a4`
(26 groups × 145 tap-visits, 3,746 measured, 24 visit-0 abstentions, 52
not-applicable final-readout cells). Authorization consumed; no retry. See
[`../reviews/inkling2-module-tap-capture-result-review-2026-12-27.md`](../reviews/inkling2-module-tap-capture-result-review-2026-12-27.md).
Implemented protocol: `protocols/measurement_contracts/neural_geometry_inkling2_module_tap_capture_protocol_v1.json`
Implemented modules:
`src/neural_geometry/inkling2_module_tap_runtime.py`,
`src/neural_geometry/inkling2_module_tap_capture.py`,
`src/neural_geometry/inkling2_module_tap_diagnostics.py`
Research synthesis:
[`inkling2-module-taps-and-neuron-basis-research-2026-12-27.md`](inkling2-module-taps-and-neuron-basis-research-2026-12-27.md)
Predecessor catalog: `sno.inkling2_model_catalog.v1`
Predecessor observer: `sno.inkling2_model_config_validation.v1`
(`inkling2_observer.py`, observer frame
`inkling2_loop_oq4e_partial_block_sum_final_nonpadding_token`)

## Goal

Define the next observer-frame contract for probing **inside** an Inkling-2-Mini
layer visit instead of only at its entry boundary, so the Neural Atlas can
separate the attention path, the routed-MoE path, the loop message bank, and
the Attention-Residual mixing that the current partial-block-sum state
conflates.

This document is contract design only. It defines no executable surface,
authorizes no capture, and changes no frozen oMLX patch digest.

## Boundary

The current observer (`inkling2_observer.capture_visit_states`) calls:

```text
Model.forward(inputs, cache=None, input_embeddings=None,
                return_hidden=True, capture_layer_ids=<visits>)
```

and reads `capture[visit]` for visits `0..47` (the partial block sum entering
the layer visit) and `capture[48]` (the final-norm readout). The model's
`Inkling2TextModel.__call__` fills `capture` in one place:

```python
if visit in capture:
    capture[visit] = h
```

The oMLX patch root is bound by eight file SHA-256 values in
`inkling2_observer.FROZEN_OMLX_PATCH_SHA256`. Any additive tap inside
`Inkling2Layer` changes at least `model.py` and therefore requires a **new
versioned observer contract with newly frozen patch digests**; the existing
contract is not edited.

## Proposed tap families

| Tap ID | Location in the oMLX Inkling2 layer | Scientific object it separates |
| --- | --- | --- |
| `visit_entry` (existing) | `h` entering `Inkling2Layer` / block stack before `_pre` | Current partial block sum entering the visit |
| `post_attention` | after the attention output and `_post_attn` mixing, before MLP input query | Attention contribution to the visit |
| `post_mlp` | after the MLP output and `_post_mlp` mixing | Routed-MoE contribution to the visit |
| `block_boundary` | after a layer whose `layer_idx % n_layers_per_attn_res_block == 0` writes a block | Attention-Residual block stack state every 6 layers |
| `attn_res_queries` | `attn_input.query`, `mlp_input.query`, `final_input.query` weights/norms | Mixing coefficients selected by each layer (aggregate only) |
| `loop_controller` | `loop_message.query`, `loop_down`, `loop_gain_forget` on loop-core layers `6..17` | What the loop carries between passes (aggregate norms only) |
| `moe_routing` | `Inkling2MoE.route` output on each layer | Top-8-of-128 routing distribution, entropy, load balance, per-expert selection counts (aggregate only) |

All values are hidden states or routing aggregates of a text-only, batch-1,
no-padding, final-token observer. Text-only means no image tokens; the 23-layer
vision tower and the 3-layer DSpark MTP draft stay outside this frame.

## Aggregate persistence rules

The only persisted states remain formal-v1 metric vectors
`[PSE_v1, Spearman_fidelity, LGD_v1, neighbor_edge_recall]` per prompt set and
per declared tap, plus the declared aggregate routing/controller summaries.
The following are never persisted:

- prompt text or prompt-text hashes;
- hidden states, activations, tensors, logits, model outputs, weights;
- per-token or per-prompt routing rows; only aggregate counts and moments.

Route histogram rows carry `layer_index`, `visit_index`, `expert_index` (0..127),
`selection_count`, `selection_share`, and `mean_router_weight`; they are
deterministic aggregates over the frozen prompt roster. Any empty expert is
reported as `0` rather than omitted, and any tap with no observed rows is
`NOT_MEASURED` rather than imputed.

## Proposed observer frame (all authorization flags false)

```json
{
  "schema_version": "sno.neural_geometry_inkling2_module_tap_capture_protocol.v1",
  "protocol_id": "neural_geometry_inkling2_module_tap_capture_protocol_v1",
  "status": "CONTRACT_READY_EXECUTION_NOT_AUTHORIZED",
  "evidence_class": "PAYLOAD_FREE_PREEXECUTION_MODULE_TAP_OBSERVER_PROTOCOL",
  "claim_classification": "preexecution_module_tap_protocol_not_model_measurement_or_scientific_evidence",
  "scientific_claim_ready": false,
  "authorization": {
    "execution_authorized": false,
    "model_cache_access_authorized": false,
    "model_load_authorized": false,
    "one_shot_authorization_present": false,
    "record_generation_authorized": false,
    "scientific_claim_authorized": false,
    "replication_authorized": false,
    "atlas_admission_authorized": false
  },
  "authorization_flag": "--authorize-inkling2-module-tap-capture-one-shot",
  "model_binding": "Inkling-2-Mini-oQ4e-mtp (same 15-file frozen digest roster as inkling2_observer)",
  "omlx_patch_file_sha256": {
    "__note__": "Re-frozen for the new oMLX patch version; values must be generated from the patched module and reviewed before any execution."
  },
  "tap_ids": [
    "visit_entry",
    "post_attention",
    "post_mlp",
    "block_boundary",
    "attn_res_queries",
    "loop_controller",
    "moe_routing"
  ],
  "capture_visit_state_indices": [0, "...", 48],
  "prohibited_keys": [
    "prompt_text", "prompts", "top_tokens", "raw_logits", "logits",
    "activations", "hidden_states", "tensors", "distance_matrix",
    "distance_matrices", "metric_arrays", "model_output", "model_outputs",
    "model_weights", "wandb_payload"
  ],
  "predecessor_bindings": [
    "neural_geometry_inkling2_mini_execution_protocol_v1",
    "neural_geometry_inkling2_mini_execution_protocol_v2",
    "neural_geometry_inkling2_model_atlas_capture_protocol_v1"
  ]
}
```

## Implemented software (2026-12-27)

- **Runtime overlay (`inkling2_module_tap_runtime.py`):**
  `InklingModuleTapSession` monkeypatches the layer class `__call__` and the
  instance `_post` / `_post_compiled` / `_post_exact` attributes in memory only,
  recording `visit_entry`, `post_attention` (the `residual` returned by
  `_post_attn`), and `post_mlp` (the layer output returned by `_post_mlp`). It
  imports no MLX/oMLX at module import time and restores every patched
  attribute on exit. No oMLX patch file is modified; the eight frozen patch
  SHA-256 values remain unchanged.
- **Protocol (`neural_geometry_inkling2_module_tap_capture_protocol_v1`):**
  canonical SHA-256
  `1e466733503acb4db7656e1901cbea90aba3f68f92f5a0df0b5454132b803b77`,
  file SHA-256
  `af492ecb6b344f59e7203622403af6299a368812f08409937a24667a139f7781`,
  reserved run ID `pythia410m-inkling2-mini-module-tap-capture-20261227-v1`,
  authorization flag `--authorize-inkling2-module-tap-capture-one-shot`, all
  authorization flags false.
- **Capture runner (`inkling2_module_tap_capture.py`, `ng-run-inkling2-module-tap-capture`):**
  captures 145 tap-visits per group (49 `visit_entry`, 48 `post_attention`, 48
  `post_mlp`) for the 26 opened groups using
  `inkling2_model_atlas_capture_v2.classify_formal_v1_visit`; explicit
  `ABSTAIN_IDENTICAL_UNIT_STATES` / `ABSTAIN_CONSTANT_DISTANCE_RANKS` /
  `NOT_APPLICABLE_FINAL_READOUT` states; no prompt text, hidden states, logits,
  or weights persisted; exact four-file aggregate-only package; attempt/failure
  receipts; authorization checked before any path or model access.
- **Diagnostics (`inkling2_module_tap_diagnostics.py`, `ng-diagnose-inkling2-module-taps`):**
  `build_module_tap_diagnostics` computes 48 visit × 3 sub-block transitions
  (`visit_entry→post_attention`, `post_attention→post_mlp`,
  `visit_entry→post_mlp`), 12 loop-core layers × 3 taps × 3 pass transitions,
  `attention_kind_summary` (40 sliding-window vs 8 full-attention visits),
  per-tap identical-prelude check for visits `6/18/30`, and the
  `post_mlp(v) == visit_entry(v+1)` wiring invariant over the 45 continuing
  visits (excluding `17`, `29`, `47`). Every diagnostic is `diagnostic_only:
  true`, `claim_upgrade: false`, `gate_effect: "none"`.

The live module-tap capture was authorized once by the owner and executed once
on the M1 Max (`2026-12-28T00:33:03Z` → `2026-12-28T00:51:53Z`); it succeeded
with package
`inkling2-module-tap-capture-2a7d4f41-a562-4dfd-9c05-f28b7a0745a4` and the
authorization is consumed. Retry under this protocol is forbidden. Routine tests
use a fake layer class only.

## Gates that must exist before implementation

1. The current Inkling v1/v2 experiment one-shots are consumed and may not be
   retried; the existing full-model capture protocol is consumed once executed
   and may not be retried under the same protocol.
2. The new tap capture must use a fresh run ID, fresh protocol file, fresh
   digest binding, and separate explicit one-shot authorization. It must not
   reuse or refit the v2 G4/G5 gates.
3. Any patched oMLX file must be reviewed and its new SHA-256 digests frozen in
   the contract before the runner is invoked. An oMLX upgrade that changes the
   patch digests requires a new contract version.
4. The module-tap output is E1 software/capture evidence. It establishes no
   mechanism, cross-model transfer, fresh-prompt generalization, replication,
   scaling, allometry, resonance, measured operational savings, atlas
   admission, or product-readiness claim.
5. The four sealed `letters` replication groups remain sealed and unopened.

## Non-goals

- No implementation of a patched oMLX module or tap runner in this increment.
- No live model load, no hidden-state persistence, no new measurement.
- No change to `inkling2_observer.py`, the frozen oMLX patch digests, or any
  consumed protocol/package.
- No mechanism or causal claim from per-tap summaries; a difference between
  `post_attention` and `post_mlp` formal-v1 vectors is a frame-dependent
  description, not proof of computation.

## Validation path when implemented

```sh
uv run pytest tests/test_inkling2_module_tap_capture.py -q
uv run ng-run-inkling2-module-tap-capture --validate-protocol
```

Routine validation must use a fake runtime only and must never import MLX or
load the checkpoint.

## Risks and rollback

| Risk | Control | Rollback |
| --- | --- | --- |
| Tap semantics conflated with residual stream | Contract names exact tap points and keeps `visit_entry` semantics explicit | Delete tap module/contract; existing observer untouched |
| Patch drift silently accepted | New patch SHA-256 digest roster required in contract; validator fail-closed on mismatch | Revert to current `inkling2_observer` contract |
| Routing aggregates leak raw rows | Only aggregate counts/shares/moments; prohibited-key scan on every read model | Reject output before writing |
| Authorization leakage | All flags false; explicit flag checked before any path or model access | Delete protocol; no model state changes |
