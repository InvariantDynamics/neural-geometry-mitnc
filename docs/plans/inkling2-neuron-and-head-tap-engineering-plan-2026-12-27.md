# Inkling-2-Mini neuron- and head-level tap engineering plan

Date: 2026-12-27
Status: `NEURON_HEAD_CAPTURE_V3_ONE_SHOT_EXECUTED_SUCCEEDED_NO_RETRY`
Current tap surface: `sno.inkling2_module_tap_capture_protocol_v1`
(consumed one-shot: `pythia410m-inkling2-mini-module-tap-capture-20261227-v1`,
package `inkling2-module-tap-capture-2a7d4f41-a562-4dfd-9c05-f28b7a0745a4`)

## Goal

Define the concrete engineering required to move from module-boundary taps
(`visit_entry`, `post_attention`, `post_mlp`) to taps that identify and observe
individual attention heads and individual MLP neurons/expert units in
`Inkling-2-Mini-oQ4e-mtp`, without modifying any frozen oMLX patch file or
breaking the payload, claim, and authorization discipline.

## What exists today

Implemented and validated payload-free:

- `inkling2_module_tap_runtime.InklingModuleTapSession` monkeypatches
  `Inkling2Layer.__call__` and the instance `_post` / `_post_compiled` /
  `_post_exact` attributes in memory, capturing:
  - `visit_entry`: `h` entering the layer visit;
  - `post_attention`: the `residual` returned by `Inkling2Layer._post_attn`
    (attention output + 4-tap `attn_conv` + residual add off a block boundary);
  - `post_mlp`: the layer output returned by `Inkling2Layer._post_mlp` (routed
    MoE output + `mlp_conv` + residual add).
- `inkling2_module_tap_capture` captures 145 tap-visits per group across the 26
  opened groups using `inkling2_model_atlas_capture_v2.classify_formal_v1_visit`
  with explicit `ABSTAIN_IDENTICAL_UNIT_STATES` /
  `ABSTAIN_CONSTANT_DISTANCE_RANKS` / `NOT_APPLICABLE_FINAL_READOUT` states.
- `inkling2_module_tap_diagnostics` computes the 48-visit × 3 sub-block
  transitions, 12 loop layers × 3 taps × 3 pass transitions, attention-kind
  summaries, the visits `6/18/30` identical-prelude check, and the
  `post_mlp(v) == visit_entry(v+1)` wiring invariant.
- The executed one-shot published `3,746` measured formal-v1 vectors and `24`
  visit-0 `visit_entry` abstentions (`52` not-applicable final-readout cells).
  No per-head or per-neuron data exists yet.
- A concurrent successor module-tap/routing capture design adds the
  `moe_routing` aggregate tap and a long-context prompt family whose prompts
  exceed the 1024-token sliding window; see below.

## What "individual neuron" and "individual head" mean for Inkling-2-Mini

Inkling-2-Mini has two very different internal unit types:

1. **Attention heads**: `24` query heads and `8` key/value heads (3 query heads
   per KV head), `head_dim = 128`, across `24` physical layers. `20` layers are
   sliding-window (`sliding_window_size = 1024`, `rel_extent = 1024`) and `4`
   layers (`5, 11, 17, 23`) are full attention. Sliding layers fuse
   `q/k/v/r/gate/sink` into `Inkling2Attention.in_proj`; full layers use
   separate `q_proj/k_proj/v_proj` plus `k_static/v_static`. Every head has a
   scalar gate (`gate`, applied in `Inkling2Attention.output` before
   `o_proj`), a scalar attention sink logit (`sink`), and learned `q_scale`
   (`[24, 128]`) and `r_scale` (`[24, 16]`); `rel_proj` is `[16, 1024]`.
   Inkling has no RoPE; position enters through the key short conv (current +
   3 previous taps) and the relative-position bias.
2. **MLP neurons**: the MLP is a sparse mixture of `128` routed experts,
   top-`8`, `0` shared experts, `intermediate_size = 1152`, `hidden_size =
   2304`, softcaps `4.0` (gate) and `25.0` (up). Therefore each layer contains
   `128 × 1,152 = 147,456` expert-intermediate units (across all `24` layers:
   `3,538,944`), of which at most `8 × 1,152 = 9,216` are active per token per
   layer. The expert weight carriers are nvfp4 on layers `0..19` and affine
   4-bit on layers `20..23`.
3. **Attention "neurons"**: the native oQ4e checkpoint has no QK neuron basis;
   Goodfire's QK-neuron model (`Goodfire/Inkling-2-Mini-QK-Neurons`) is a
   different checkpoint trained with 256 ReLU neurons per Q/K head and a 7%
   firing cap. In native Inkling the natural attention units are heads, the
   per-head gate, the per-head sink, and the `rel_proj` components; native Q/K
   "neuron" directions can only be recovered by a separate basis analysis
   (SVD/ICA over captured Q/K states), not by reading the checkpoint's weights.

## Engineering stages

### Stage A — Cheap per-head summaries (in-memory overlay, no oMLX file edits)

Target: observe every attention head's scalar behavior at the final token for
every layer visit with minimal compute.

Hook location: wrap `Inkling2Attention.output` on the class
(`omlx.patches.inkling2.model.Inkling2Attention.output(out, gate)`) or record
inside the runtime's layer wrapper. At this point:

- `out` has shape `[batch, 24, tokens, 128]` (head-major) before gating;
  `gate` has shape `[batch, tokens, 24]` (one scalar per head);
- `self.o_proj` is `[hidden, 24*128]`.

For the final token, aggregate per head `h`:

- `output_norm[h] = ||out[0, h, -1, :]||_2`;
- `gate[h] = gate[0, -1, h]`;
- `sink[h] = sink[0, -1, h]` (captured in `project`, not `output`; see below);
- `q_norm_per_head`, `k_norm_per_head` from `project` returns
  (`q` shape `[B, 24, L, 128]`, `k` shape `[B, 8, L, 128]`) for the final
  token;
- optional `head_contribution_share[h] = ||output_gate(out, gate)[..., h, :]||_2
  / sum_h ...` — a deterministic per-head output-norm share, computed from the
  same tensors; it is a descriptor of this layer visit, not a neuron claim.

Persistable aggregate per (group, visit, head): mean and max over prompts of
output norm, gate, sink, Q/K norms, and share; plus per-head rank order by mean
output norm. No per-prompt rows and no raw tensors.

Hook details:

- `Inkling2Attention.project` returns
  `(q, k, v, rel, gate, sink, ks, vs)` in head-major form; `sink` is available
  immediately, `gate` is returned twice (in `project` and `output`), and `q/k`
  are post-clip / post-log-scaling. We can capture them either by wrapping
  `project` or by re-wrapping `attend`; wrapping `project` is the cleanest single
  point.
- `Inkling2Attention.output` returns `_linear(self.o_proj, kernels.output_gate(out, gate))`;
  wrapping it gives `out` and `gate` and the final projected result.

Cost per (prompt, layer visit, final token): read `24 × 128` values from `out`,
`8 × 128` from `k`, `24 × 128` from `q`, plus 24 gate/sink scalars. That is
~8k floats per layer visit, trivial compared with the forward pass. Eager
materialization at `project`/`output` is already in the graph for every visit
(we bypass `mx.compile` in the current overlay), so the added cost is the
final-token slicing plus a `.tolist()`/`np.asarray` of small arrays.

### Stage B — Per-KV-head and per-expert contribution at the MLP boundary

Two cheap additions that need no deep kernels:

1. **Per-expert MoE contribution**: in the current runtime, the `tap_post`
   wrapper calls `layer.mlp.unreduced(x, x32, sorted_rows=True)` and receives
   `(z, zw, rows)` where `z` has shape `[tokens, 8, 2304]` and `zw` has shape
   `[tokens, 8]` (before `w2` post-scale? `Inkling2Experts.unreduced` already
   multiplies `weights` by `s2` when present). For the final token, record for
   each of the 8 selected experts:
   - `expert_index` (from `layer.mlp.route(...)` or by reusing the routing hook);
   - `router_weight` (`zw[-1, j]`);
   - `output_norm = ||z[-1, j, :]||_2`;
   - `weighted_output_norm = ||zw[-1, j] * z[-1, j, :]||_2` (the contribution
     to the pre-conv MLP sum).
   Aggregate per (group, visit, expert): selection count, mean router weight,
   mean output norm, mean weighted output norm. Persist all 128 experts (zeros
   for unselected) so absent experts remain visible.
2. **AttnRes and loop controller aggregates**: from `Inkling2Layer._pre` and
   `_post_attn`, the layer computes `AttnResQuery` softmax mixtures over the
   block stack (`kernels.attn_res_mix`). The mixing weights are not returned by
   the fused kernels; the clean engineering option is to expose them via a debug
   path (a new versioned oMLX patch or a reference recomputation
   `attn_res_mix` that returns weights), then aggregate per (group, visit) the
   top-1 share and entropy over depth sources. The loop controller gates
   (`loop_down`/`loop_gain_forget` shapes `(4, 2, H, 64)` and `(4, 64, 2H)`)
   are applied inside `_mix_messages_normed`; capturing their scalar norms or
   message contributions is feasible with the same additive hook strategy.

### Stage C — MoE routing aggregate tap and long-context prompt family

(Implemented in the capture v2 path in this increment; not executed.)

- Runtime v2 patches `Inkling2MoE.route(x, x32)` and records the final-token top-8 expert indices and
  normalized weights per active visit; the capture aggregates per (group, visit):
  `selection_counts[128]`, `selection_share[128]`, `mean_router_weight[128]`,
  `mean_top8_weight_entropy`, `unique_expert_count`,
  `max_expert_selection_share`.
- Long-context prompt family:
  `protocols/measurement_contracts/neural_geometry_inkling2_long_context_prompt_family_v1.json`
  plus `long_context_compass_cycle_v0` and
  `long_context_compass_cycle_shuffled_labels_v0` (2 sets × 8 prompts, cycle of
  8 compass labels). Every prompt is `1,381–1,383` Inkling tokens (measured on
  the frozen `tokenizer.json`, SHA-256 `7f332727…`) against a `1024`-token
  sliding window, with the concept label deliberately near the start of the
  prompt and >1,024 tokens before the final token.
- The successor protocol (`neural_geometry_inkling2_module_tap_capture_protocol_v2`)
  binds this family, adds `moe_routing`, reserves a fresh run ID, keeps all
  authorization flags false, and requires a separate explicit one-shot
  authorization.

### Stage D — Final-token attention-row summaries (head attention patterns)

The production attention kernels (`gqa_flash_decode_attention_q8`,
`banded_sink_attention`, `_long_attention`) return only the weighted value
output, not attention weights. To observe where each head attends we need one
of:

1. **Reference final-token score recomputation** (preferred, no kernel change):
   in the `project`/`attend` wrapper, after `project` returns head-major
   `q, k, v, rel, gate, sink`, compute the logits for the final token against all
   visible keys with the frozen formula:
   - `score = dot(q[0, h, -1, :], k[0, kv_head(h), t, :]) / sqrt(128) + rel[0, -1, h, t]`
     (verify exact relative-bias index convention from `kernels.banded_sink_attention`);
   - apply causal mask, sliding-window mask for the 20 sliding layers
     (`sliding_window_size = 1024`), and concatenate the sink logit before
     softmax;
   - validate the recomputation by recomputing the weighted value sum and
     comparing it with `attend(...)` output for the final token (max absolute
     difference tolerance frozen in the protocol); only if equivalence passes
     may the attention row be used.
   - Aggregate per (group, visit, head): entropy, sink probability, top-1/top-5
     attention shares, attention mass beyond the sliding window (sliding layers),
     mean and max attended distance. Never persist the full `[heads, keys]` row
     in Git.
2. **Kernel-level debug return** (fallback if reference equivalence fails):
   add an optional `return_weights` flag to the oMLX attention kernels in a new
   versioned patch, update the frozen patch digests in the observer contract,
   and persist only aggregates. This is more invasive and should be a last
   resort.

Cost: for each (prompt, layer visit) the final-token attention row is
`24 heads × visible keys`. On the frozen 26-group roster max length is `51`
tokens (`741` prompts, `12,771` active tokens), so at most ~1,224 floats per
layer visit; on the long-context family (`1,381–1,383` tokens) it is up to
~33,000 floats per layer visit per prompt. Computing this in float32 in NumPy
for a subset of prompts or aggregating on-device is tractable; on the long
context family it must be aggregated on the M1 Max without storing raw rows.

### Stage E — MLP neuron-level activation observation

The SwiGLU activation is computed in `Inkling2Experts.routes` via
`_softcapped_swiglu(gate, up, gcap, ucap, s13)`; its output has shape
`[routes, 1, 1152]` (or `[N, K, 1152]` depending on the route path) before
`w2`. There are two routes:

1. **Per-expert output decomposition (cheap, Stage B)** already shows which of
   the 128 experts contribute at a visit, but not which of the 1,152
   intermediate units inside each expert fire.
2. **Individual neuron capture** requires hooking `_softcapped_swiglu` (module
   function in `omlx.patches.inkling2.model`) during eager `routes` execution,
   or replicating the selected experts' `w13` → softcapped SwiGLU path for the
   final token. The hook receives the full `act` tensor for the final token's
   8 selected experts (`8 × 1152 = 9,216` values) per layer visit. Persist only
   aggregates:
   - per (group, visit): count of active neurons (`act > 0`), activation
     entropy, top-`k` neuron identities (`expert_index`, `neuron_index`,
     `activation`), per-expert active-neuron count;
   - per (group, visit, expert): mean activation, top-`5` neuron indices and
     values.

   Note that `_softcapped_swiglu` is also called by the full attention or
   other paths? Grep confirms it is the MoE activation helper; the wrapper must
   check that the active call belongs to the current layer visit and a routed
   expert stack (shape checks), otherwise pass through untouched. The softcaps
   `mlp_gate_softcap = 4.0` and `mlp_up_softcap = 25.0` already bound the
   values, so top-k selection is deterministic and finite.

3. **Full neuron activation dumps** (optional exploratory): if a later protocol
   authorizes it, write raw per-(prompt, visit, expert) activations under
   `NG_LAB_ROOT` outside Git (never in the repo), with a manifest and retention
   policy; the default engineering path is aggregate-only.

### Goodfire comparison boundary

Goodfire's article reports a modified Inkling-2-Mini checkpoint where Q/K
projections are replaced by 256 ReLU neurons per head and trained to preserve
next-token predictions. They report, among other things, ~12 query and ~15 key
neurons active per word, 3–4% of Q/K neurons accounting for 90% of L1 norm
mass, and that weak activations matter less than their magnitude suggests. Their
released checkpoint is a different model. We can:

- use their findings as an external anchor for **where** to look (per-head Q/K
  sparsity, attention/MLP separation, loop-visit pooling);
- compare our native Inkling head/neuron aggregate statistics with the
  qualitative pattern they report only as a separate model observation, never as
  a weight-level transfer or a reproduction of their neuron dictionary;
- use the oMLX native `gate` and `sink` to measure per-head gating/sparsity in
  the unmodified oQ4e model.

## Data volume and performance budget

| Tap | Values per (prompt, layer visit) | For 26 groups × 741 prompt rows × 48 visits | Persisted form |
| --- | ---: | ---: | --- |
| State taps (existing) | 3 × 2,304 | small aggregates | formal-v1 vector per (group, tap, visit) |
| Per-head output/gate/sink | 24 × (128 + 3) ≈ 3.1k | ~3.1k × 35,568 ≈ 0.11B floats if raw | per-(group, visit, head) means/max only |
| Per-expert contribution | 8 × 2,304 ≈ 18k | ~0.65B floats if raw | per-(group, visit, 128) scalar aggregates |
| MoE routing | 8 ids + 8 weights = 16 | 0.57M values | per-(group, visit) 128-count aggregates |
| Attention row (long context) | 24 × ~1,382 ≈ 33k | ~1.2B floats if raw | per-(group, visit, head) entropy/top-k/sink summary |
| MLP neuron activation (long context) | 8 × 1,152 ≈ 9.2k | ~0.33B floats if raw | top-k and counts only |

Only aggregates may be committed/read-modeled; raw floats may only be written
under `NG_LAB_ROOT` outside Git if a future protocol declares them.

## Contract and governance checklist for each stage

1. New frozen protocol JSON with all authorization flags false, a fresh reserved
   run ID, and a new one-shot flag; never reuse or retry a consumed one-shot.
2. New observer-frame contract naming exact tap points, units, aggregation rule,
   abstention states, and prohibited keys.
3. Reversible in-memory overlay (preferred) or a new versioned oMLX patch with
   newly frozen `FROZEN_OMLX_PATCH_SHA256` digests. Never silently edit installed
   oMLX files.
4. Fake-runtime tests: deterministic capture, authorization-first refusal before
   any path or model access, attempt/failure receipts, exact package validation,
   tamper rejection, no prompt text/hidden states/logits/weights.
5. Read-model ingestion in a new versioned Inkling Model Atlas contract; no
   change to prior frozen contracts.
6. One explicit owner one-shot authorization per execution; preserve failure or
   success; no retry under the same protocol.

## Validation path (when implemented)

```sh
uv run pytest tests/test_inkling2_module_tap_runtime.py tests/test_inkling2_module_tap_capture.py tests/test_inkling2_module_tap_diagnostics.py -q
uv run ng-run-inkling2-module-tap-capture --validate-protocol
uv run ng-validate-inkling2-long-context-prompt-family --repo-root .
```

Routine validation must never import MLX/oMLX or load the checkpoint.

## Risks and rollback

| Risk | Control | Rollback |
| --- | --- | --- |
| Head/neuron hooks change model numerics | Recompute/replicate only after `project`/`unreduced`; validate unchanged layer output on first prompt (max abs difference 0.0) before capture | Disable wrapper; v1 runtime untouched |
| Attention-row recomputation disagrees with kernel | Require equivalence check against `attend` output before recording; otherwise record NOT_MEASURED | Drop Stage D; keep Stages A–C |
| Memory blow-up on long context | Only final-token slices and on-device aggregates; raw dumps forbidden in repo | Stop before capture; no output |
| Neuron/head results overclaimed | All docs say module/head/neuron summaries are descriptive under one observer frame; claim ceiling E1 | Delete read model/diagnostics; capture packages remain |
| Needing a new oMLX patch | Versioned contract with new patch digests; existing contract remains frozen | Restore prior observer module/contract |

## Implemented and executed neuron/head capture v3 (2026-12-28)

Stages A, B (per-expert contribution), D, and E are implemented as the payload-free
successor capture v3. The owner-authorized one-shot was then executed once on the
M1 Max and succeeded; see the outcome below.

- **Protocol:** `protocols/measurement_contracts/neural_geometry_inkling2_module_tap_capture_protocol_v3.json`
  - `protocol_id = neural_geometry_inkling2_module_tap_capture_protocol_v3`
  - canonical SHA-256 `29a639ba504ec6b9f6f907a30695df2c8983a2578ddd88be88a829c24ea10bb9`
  - file SHA-256 `004f386eb2b6db1ffa27f1c4b5a4f5a4ed0151d9a0257f5d6564a4daa51f6bb4`
  - reserved run ID `pythia410m-inkling2-mini-module-tap-capture-20261227-v3`
  - one-shot flag `--authorize-inkling2-module-tap-capture-one-shot-v3` (all authorization flags false in the file)
  - supersedes the consumed module-tap/routing v2 protocol (`99116cfb…`) and binds the consumed v1/v2 module-tap and full-model capture v2 one-shots without reopening them
- **Runtime overlay:** `src/neural_geometry/inkling2_module_tap_runtime_v3.py`
  - `InklingModuleTapSessionV3(InklingModuleTapSessionV2)`; schema `sno.inkling2_module_tap_runtime.v3`
  - overrides instance `_pre` / `_pre_compiled` / `_pre_exact` with an eager wrapper that captures final-token `q`, full-sequence `k`/`v`, final-token `rel`, `gate`, and `sink`; overrides `_post*` to capture the pre-gate attention output and gate, full-sequence MLP route outputs and effective weights, and routed-expert MLP activation rows; patches the layer module global `_softcapped_swiglu`; restores every attribute and the module global on exit
  - modifies no oMLX patch file; the eight frozen patch digests remain unchanged
  - real oMLX 0.8.9 interface note: `Inkling2Attention.project` returns `gate` width `24 * 128 = 3072` (per-head-dim, not scalar per head) and `sink` `[B, L, 24]`; `k`/`v` are retained across the sequence because final-token attention rows need all keys/values
- **Capture runner:** `src/neural_geometry/inkling2_module_tap_capture_v3.py` (`ng-run-inkling2-module-tap-capture-v3`)
  - eight tap ids: `visit_entry`, `post_attention`, `post_mlp`, `moe_routing`, `attention_heads`, `expert_contribution`, `attention_rows`, `mlp_neurons`; 385 tap-visits per group (145 state + 240 aggregate)
  - reuses `inkling2_module_tap_capture_v2.compute_v2_vectors` for state vectors and routing via a recording proxy, and adds the four aggregate sections in `compute_v3_vectors`
  - exact four-file aggregate-only outside-Git package, authorization-first CLI (refusal exit 1 before path/model access), attempt/failure receipts, deterministic validation replay, and ingestion
  - attention-row equivalence tolerance `0.01`; a failed equivalence is recorded as `ABSTAIN_ATTENTION_ROW_EQUIVALENCE_FAILED` per head/visit, never substituted; MLP/attention rows persist aggregates only
- **Tests:** `tests/test_inkling2_module_tap_runtime_v3.py` (16 tests) and `tests/test_inkling2_module_tap_capture_v3.py` (12 tests). Fake numpy runtime only; no `mlx`/`omlx` import and no model load.
- **Validation executed:** `uv run pytest tests/test_inkling2_module_tap_runtime_v3.py tests/test_inkling2_module_tap_capture_v3.py -q`; `uv run pytest tests/test_inkling2_module_tap_runtime.py tests/test_inkling2_module_tap_runtime_v2.py tests/test_inkling2_module_tap_runtime_v3.py -q`; `uv run ng-run-inkling2-module-tap-capture-v3 --validate-protocol`; refusal check without the flag.
- **One-shot command (executed once on the M1 Max with owner approval):**
  ```sh
  uv run ng-run-inkling2-module-tap-capture-v3 \
    --repo-root . \
    --model-dir /outside-git/omlx-models/Inkling-2-Mini-oQ4e-mtp \
    --output-dir /outside-git/inkling2-module-tap-capture-v3/package \
    --attempt-receipt /outside-git/inkling2-module-tap-capture-v3/attempt-receipt.json \
    --failure-receipt /outside-git/inkling2-module-tap-capture-v3/failure-receipt.json \
    --authorize-inkling2-module-tap-capture-one-shot-v3
  ```
- **One-shot outcome:** the owner-authorized run
  `pythia410m-inkling2-mini-module-tap-capture-20261227-v3` ran once on the M1 Max
  (`2026-12-28T06:47:30Z` → `2026-12-28T07:00:25Z`), exited `0`, and published valid
  package `inkling2-module-tap-capture-21f3d493-1bb7-4f99-9640-10892fe66053`.
  Counts: `285` measured state vectors, `5` visit-0 abstentions, `4` not-applicable
  cells, `480` aggregate observations, `2,304` attention-head observations, `2,280`
  measured and `24` abstained attention-row head observations (all sliding-window,
  frozen `0.01` tolerance), `12,288` expert-contribution observations, `96` MLP-neuron
  visit aggregates and `12,288` expert observations, `768` routing observations.
  Determinism `max_absolute_difference = 0.0`, routing and effective route weights
  identical, `385` tap-visits. State taps and `moe_routing` are bit-identical to the
  consumed v2 module-tap package. Full evidence:
  [`../reviews/inkling2-neuron-head-tap-capture-v3-result-review-2026-12-28.md`](../reviews/inkling2-neuron-head-tap-capture-v3-result-review-2026-12-28.md).
- **Retry:** the v3 one-shot is consumed and retry under this protocol is forbidden.
- **OFS scientific bundle artifact (2026-12-28):** the capture is carried by the additive M4
  scientific-bundle section `neuronHeadCapture` (proto field 20, digest profile
  `OFS_BUNDLE_DIGEST_V1_M4_NEURON_HEAD`) in
  `invariantcomputer/fixtures/neural-atlas-bundle.m4-neuron-head.v1.json` (569,338 bytes,
  SHA-256 `e524a1df…c3d7`, canonical manifest `c5d0f5ce…7a01`), validated by the Go runtime
  and Swift ICWorkspace validators and rendered by the InvariantOS Neural Atlas prototype
  (`worldset-os` commit `f2ecfe7`).
- **Not yet implemented:** diagnostics v3 and neural-atlas v5 read-model ingestion of the
  executed neuron/head aggregate package. No scientific claim is established; the claim ceiling
  remains E1.
