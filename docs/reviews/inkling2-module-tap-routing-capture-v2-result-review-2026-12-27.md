# Inkling-2-Mini module-tap and MoE-routing capture v2 one-shot result review

Date: 2026-12-27 (attempt window `2026-12-28T02:02:32Z` → `2026-12-28T02:14:20Z`)
Disposition: `INKLING2_MODULE_TAP_ROUTING_CAPTURE_V2_ONE_SHOT_PASS_LONG_CONTEXT`
Retry disposition: `NO_RETRY_UNDER_MODULE_TAP_V2`
Claim upgrade: `none`

## Executive conclusion

The owner-authorized v2 module-tap/routing one-shot
(`pythia410m-inkling2-mini-module-tap-capture-20261227-v2`) ran once on the M1
Max and published a valid aggregate-only four-file capture package:

- Package ID: `inkling2-module-tap-capture-fee7a937-72f8-4c4e-991d-c7af4b81a530`
- Protocol: `neural_geometry_inkling2_module_tap_capture_protocol_v2`
  (canonical SHA-256 `99116cfb…`, file SHA-256 `922f96c7…`)
- Prompt family: `long_context_compass_cycle_v0` and
  `long_context_compass_cycle_shuffled_labels_v0`, 16 prompts total, each
  `1,381–1,383` Inkling tokens — every prompt exceeds the `1024`-token sliding
  window (`all_prompts_exceed_sliding_window: true`).
- State taps (`visit_entry`, `post_attention`, `post_mlp`):
  - `285` `MEASURED_VECTOR`
  - `5` `ABSTAIN_IDENTICAL_UNIT_STATES`
  - `4` `NOT_APPLICABLE_FINAL_READOUT`
- MoE routing tap (`moe_routing`): `768` final-token observations
  (`16` prompts × `48` layer visits), `6,144` expert selections.
- Repeated-forward determinism: `max_absolute_difference = 0.0` and
  `routing_identical = true` across all `193` tap-visits (145 state tap-visits
  plus 48 routing visits).
- No prompt text, hidden states, logits, or weights were persisted. The
  authorization is consumed and retry under this protocol is forbidden.

The v2 capture diagnostics were computed on the M5 Max and validate
(`inkling2_module_tap_diagnostics_v2.json`, 682,664 bytes, SHA-256
`6c6df0e90680591deca929be32395daf8ba91555ff4298a7830927d57591ae93`). All
findings are descriptive E1 capture/diagnostic evidence. The sliding window is
now active; the results do not establish a mechanism or upgrade any scientific
claim.

## Exact source binding

| Field | Frozen value |
| --- | --- |
| One-shot run ID | `pythia410m-inkling2-mini-module-tap-capture-20261227-v2` |
| Capture package ID | `inkling2-module-tap-capture-fee7a937-72f8-4c4e-991d-c7af4b81a530` |
| Capture protocol | `neural_geometry_inkling2_module_tap_capture_protocol_v2` |
| Protocol canonical SHA-256 | `99116cfb54fa47e1a30e6e4fa38e779d21638ea499a4691dbf6822f4081f35b6` |
| Protocol file SHA-256 | `922f96c78048f6c49994f6563108c32b72fbd3af3c911e2cc12fda72b0f6a6d3` |
| Model | `Inkling-2-Mini-oQ4e-mtp`, 15 checkpoint files, `16,873,811,514` bytes, all digests verified |
| Host / runtime | local Apple M1 Max host, Apple M1 Max, 32 GiB, macOS 26.2; Python `3.11.18`, oMLX `0.8.9`, MLX `0.32.5` |
| Attempt window | `2026-12-28T02:02:32.833793Z` → `2026-12-28T02:14:20.259318Z` |
| Timings | model load `4.191 s`; determinism `9.191 s`; generation `58.925 s`; 16 prompts; 22,112 active tokens |
| Attempt receipt SHA-256 | `1864d788af6cba5e3a314b765ce6feb6a88fb801cdacb46a0ed25effdb2d65bb` |
| Run log SHA-256 | `9fcf01af4e4ae243e19b4a61cedb4ced5d548806b5e97329056007186aaf2139` |
| M1 Max package dir | `~/neural-geometry-lab/runs/2026-12-27-inkling2-module-tap-capture-v2/package` |
| M5 Max copy | `$NG_LAB_ROOT/reports/2026-12-27-inkling2-module-tap-capture-v2/package` |

Exact command run on the M1 Max:

```sh
cd ~/neural-geometry-lab/code/neural-geometry
env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE PYTHONPATH=src \
  /opt/homebrew/Cellar/omlx/0.8.9/libexec/bin/python3.11 \
  -m neural_geometry.inkling2_module_tap_capture_v2 \
  --repo-root . \
  --protocol protocols/measurement_contracts/neural_geometry_inkling2_module_tap_capture_protocol_v2.json \
  --model-dir ~/.omlx/models/Inkling-2-Mini-oQ4e-mtp \
  --output-dir ~/neural-geometry-lab/runs/2026-12-27-inkling2-module-tap-capture-v2/package \
  --attempt-receipt ~/neural-geometry-lab/runs/2026-12-27-inkling2-module-tap-capture-v2/attempt-receipt.json \
  --failure-receipt ~/neural-geometry-lab/runs/2026-12-27-inkling2-module-tap-capture-v2/failure-receipt.json \
  --authorize-inkling2-module-tap-capture-one-shot-v2
```

The oMLX server model was unloaded before the capture and reloaded afterwards;
`/health` returned `loaded_count: 1`.

## Capture package files

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `inkling2_module_tap_capture_plan.json` | 6,542 | `697ae08bcbe11efb18c367221fa56788003596785b121517464ac42ecb78ccea` |
| `inkling2_module_tap_capture_visit_vectors.jsonl` | 237,066 | `8b51bd15c96ec20efa3e6a43601c9aa49b71a0fe241ee5340998d39f169506a2` |
| `inkling2_module_tap_capture_summary.json` | 1,336 | `79d9912ffeb7962b04247d1efed31ee477208200e7d62611d6f544b126d95022` |
| `inkling2_module_tap_capture_manifest.json` | 2,729 | `a0b858234d77c47104ea76d2ffb618476dc2732c6e104f76c3adbc975fe63026` |

## Validation on the M5 Max

`uv run ng-run-inkling2-module-tap-capture-v2 --repo-root . --validate-package
~/Research/neural-geometry-lab/reports/2026-12-27-inkling2-module-tap-capture-v2/package`
returned:

```json
{
  "abstained_vector_count": 5,
  "active_token_count": 22112,
  "all_prompts_exceed_sliding_window": true,
  "authorization_consumed": true,
  "capture_complete": true,
  "capture_executed": true,
  "group_count": 2,
  "max_prompt_token_count": 1383,
  "measured_vector_count": 285,
  "min_prompt_token_count": 1381,
  "not_applicable_count": 4,
  "one_shot_run_id": "pythia410m-inkling2-mini-module-tap-capture-20261227-v2",
  "package_id": "inkling2-module-tap-capture-fee7a937-72f8-4c4e-991d-c7af4b81a530",
  "protocol_id": "neural_geometry_inkling2_module_tap_capture_protocol_v2",
  "replication_opened": false,
  "routing_observation_count": 768,
  "routing_visit_count_per_group": 48,
  "schema_version": "sno.inkling2_module_tap_capture_package_validation.v2",
  "scientific_claim_ready": false,
  "sliding_window_size": 1024,
  "tap_ids": ["visit_entry", "post_attention", "post_mlp", "moe_routing"],
  "tap_visit_count_per_group": 193,
  "valid": true,
  "vector_status_counts": {
    "ABSTAIN_IDENTICAL_UNIT_STATES": 5,
    "MEASURED_VECTOR": 285,
    "NOT_APPLICABLE_FINAL_READOUT": 4
  },
  "visit_state_count": 49
}
```

## Per-group capture result

| Group | Prompts | Active tokens | Prompt token range | Measured | Abstained | Not applicable |
| --- | ---: | ---: | --- | ---: | ---: | ---: |
| `long_context_compass_cycle_v0` (positive) | 8 | 11,056 | 1,382–1,382 | 141 | 4 | 2 |
| `long_context_compass_cycle_shuffled_labels_v0` (control) | 8 | 11,056 | 1,381–1,383 | 144 | 1 | 2 |

Abstentions:

- **Positive group**: `visit_entry` at visits `0` and `1`, and `post_attention`
  at visit `0`, and `post_mlp` at visit `0`.
- **Shuffled control**: `visit_entry` at visit `0` only.

Why: every prompt ends with the same final token, so the visit-0 entry state (the
normalized final-token embedding) is identical across units. Layer 0 is a
sliding-window layer; at the final token it can only see the last `1024` tokens,
which are identical across units. Therefore the positive group (all prompts
exactly `1,382` tokens) produces identical post-attention and post-MLP states at
visit 0 and an identical visit-1 entry state, all recorded as abstentions. The
shuffled control prompts have lengths `1,381–1,383`, so its layer-0 states differ
only by floating-point noise; its early scale fits are correspondingly huge
(`post_attention` visit 0 `scale_fit = 59,233,962.98`, visit 1
`262,708.57`, visit 2 `106,851.80`, compared with ~`3,000–9,000` from visit 3
onward). Those early control cells are effectively near-degenerate and should
not be read as substantive geometry.

A two-hop sliding-window propagation path explains the first non-identical
sliding-layer signal in the positive group: layer 0 at positions within the
window of the prompt start can see the differing label, and layer 1 at the final
token can attend to those layer-0 outputs. The positive group's `post_attention`
at visit 1 is the first measured sliding-window cell and has a very large scale
fit (`1,803,197.66`). Layer 5 is the first full-attention layer, and from visit
3–4 onward scale fits settle into the thousands.

## Tap diagnostics (`sno.inkling2_module_tap_diagnostics.v2`)

- **Cross-tap wiring invariant** (`post_mlp(v) == visit_entry(v+1)`):
  `identical = true`, `max_absolute_difference = 0.0` over `45` continuing
  visits (`0..16`, `18..28`, `30..46`).
- **Identical-prelude check** (visits `6/18/30`): `visit_entry`
  `identical = true` (`0.0`); `post_attention` and `post_mlp` are not identical
  (`max_absolute_difference = 0.375` and `0.546867`) because the loop passes
  use different loop messages and block context.
- **Attention-kind summary (full-coverage visits only)**:

| Attention kind | Visits | Attention transition mean RMS | MLP transition mean RMS | Whole-layer mean RMS |
| --- | ---: | ---: | ---: | ---: |
| `sliding_window` (partial: visits 0, 1) | 38 full | `0.053157` | `0.076543` | `0.086321` |
| `full_attention` | 8 | `0.108341` | `0.049618` | `0.115400` |

- **Per-visit summary (visits 2..47, both groups where measured)**: attention
  transition mean `0.062754`, MLP transition mean `0.071860`, whole-layer mean
  `0.091378`; attention exceeds MLP on `15` of `46` visits.
- **Top attention-transition visits**: visit 5 (layer 5, full attention)
  `0.211155`; visit 18 (layer 6, pass 1) `0.202295`; visit 23 (layer 11,
  pass 1, full attention) `0.199037`; visit 30 (layer 6, pass 2) `0.192352`.
- **Top MLP-transition visits**: visit 2 (layer 2) `0.229955`; visit 19
  (layer 7, pass 1) `0.203645`; visit 0 (layer 0) `0.201792` (post-attention to
  post-MLP, 2 groups; entry abstained).
- **Loop-pass transitions (mean over 12 core layers)**:
  - `visit_entry`: `0.131276` (0→1), `0.108649` (1→2), `0.146515` (0→2)
  - `post_attention`: `0.124999`, `0.101536`, `0.149291`
  - `post_mlp`: `0.141409`, `0.112395`, `0.156404`

## MoE routing aggregates (`sno.inkling2_moe_routing_diagnostics.v1`)

- `768` final-token observations (`16` prompts × `48` visits), `6,144`
  top-8 selections; each visit has `16` observations and sums to
  `16 × 8 = 128` selections.
- Unique experts selected per visit: `8` to `15` (mean `9.8125`) out of `128`.
- `max_expert_selection_share = 1.0` at all `48` visits: at least one expert
  is selected by all 16 prompts at every layer visit.
- Mean top-8 router-weight entropy per visit: `1.7511` to `2.0748`
  (mean `2.0008`; natural log of 8 is `2.0794`), i.e. weights within the
  selected set are nearly uniform.
- Visit 0 (layer 0): every prompt selects the same eight experts
  (`8, 32, 43, 51, 70, 83, 95, 104`), each with selection count `16`, because
  the visit-0 entry state is identical across prompts.
- Aggregated across all visits: `119` of `128` experts are selected at least
  once; `9` are never selected. Most-selected experts: `43` (177), `30` (164),
  `0` (131), `110` (123), `72` (119), `21` (115), `92` (106), `62` (96).
- Per-visit `selection_counts`, `selection_share`, `mean_router_weight`,
  `top_experts` (top 10) and entropy are stored in the diagnostics JSON; no
  per-token routing rows are persisted.

## Claim adjudication

Supported: a valid, deterministic, aggregate-only v2 capture package over the
frozen long-context family that activates the 1024-token sliding window, and a
validated diagnostics v2 artifact. The cross-tap wiring invariant and the
visit-entry prelude identity hold exactly on the real model.

Not established: any mechanism, causal attribution to attention/MLP/experts/
neurons, neuron-basis claim, cross-model transfer, fresh-prompt generalization,
replication (four `letters` groups remain sealed), scaling, allometry,
resonance, measured operational savings, atlas admission, or product readiness.
The sliding-window vs full-attention contrast is descriptive over 2 groups and
does not establish a sparse-attention mechanism.

## Open issue for the next protocol version

The exact-equality abstention rule (`np.all(unit_states == unit_states[0])`)
caught the positive group's layer-0 abstentions, but the shuffled control's
differing prompt lengths produced floating-point-distinct unit states that were
mathematically identical under the sliding-window mask; the huge `scale_fit`
values (`~5.9e7` at visit 0) reveal this. A future capture protocol should
predeclare a degenerate-distance tolerance or a documented near-identical-state
abstention rule, or fix prompt lengths per group, before treating those early
control vectors as measurements.
