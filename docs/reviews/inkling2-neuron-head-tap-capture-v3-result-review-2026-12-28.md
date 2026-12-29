# Inkling-2-Mini neuron- and head-level tap capture v3 one-shot result review

Date: 2026-12-28 (attempt window `2026-12-28T06:47:30Z` → `2026-12-28T07:00:25Z`)
Disposition: `INKLING2_NEURON_HEAD_TAP_CAPTURE_V3_ONE_SHOT_PASS`
Retry disposition: `NO_RETRY_UNDER_MODULE_TAP_V3`
Claim upgrade: `none`

## Executive conclusion

The owner-authorized v3 neuron/head capture one-shot
(`pythia410m-inkling2-mini-module-tap-capture-20261227-v3`) ran once on the M1
Max and published a valid aggregate-only four-file capture package (exit `0`):

- Package ID: `inkling2-module-tap-capture-21f3d493-1bb7-4f99-9640-10892fe66053`
- Protocol: `neural_geometry_inkling2_module_tap_capture_protocol_v3`
  (canonical SHA-256
  `29a639ba504ec6b9f6f907a30695df2c8983a2578ddd88be88a829c24ea10bb9`,
  file SHA-256
  `004f386eb2b6db1ffa27f1c4b5a4f5a4ed0151d9a0257f5d6564a4daa51f6bb4`)
- Prompt family: `long_context_compass_cycle_v0` and
  `long_context_compass_cycle_shuffled_labels_v0`, 16 prompts total, each
  `1,381–1,383` Inkling tokens — every prompt exceeds the `1024`-token sliding
  window (`all_prompts_exceed_sliding_window: true`).
- State taps (`visit_entry`, `post_attention`, `post_mlp`): `285`
  `MEASURED_VECTOR`, `5` `ABSTAIN_IDENTICAL_UNIT_STATES`, `4`
  `NOT_APPLICABLE_FINAL_READOUT`. The state taps and `moe_routing` aggregates
  are bit-identical to the preserved v2 module-tap/routing package
  `inkling2-module-tap-capture-fee7a937-72f8-4c4e-991d-c7af4b81a530`.
- Aggregate observations: `480` (`2` groups × `240` aggregate tap-visits:
  `moe_routing`, `attention_heads`, `expert_contribution`, `attention_rows`,
  `mlp_neurons`).
  - `attention_heads`: `2,304` head-visit aggregates (`2` groups × `48` visits
    × `24` query heads).
  - `expert_contribution`: `12,288` expert-visits (`2` × `48` × `128`
    experts, zeros for unselected).
  - `attention_rows`: `2,280` measured head-visits and `24` abstained
    head-visits under the frozen `0.01` weighted-value-sum equivalence
    tolerance (`2` groups × `48` visits × `24` heads = `2,304`).
  - `mlp_neurons`: `96` visit aggregates (`2` × `48`) and `12,288`
    per-expert aggregates, with global top-16 and per-expert top-5 neuron
    identities per visit.
  - `moe_routing`: `768` final-token observations (`16` prompts × `48`
    visits), `6,144` expert selections.
- Repeated-forward determinism: `max_absolute_difference = 0.0`,
  `routing_identical = true`, `expert_route_weights_identical = true` across
  all `385` tap-visits (145 state + 240 aggregate).
- `authorization_consumed: true`, `replication_opened: false`,
  `retry_under_same_protocol_authorized: false`, `analysis_performed: false`,
  `atlas_admission_established: false`, `scientific_claim_ready: false`,
  `evidence_stage: "E1"`.
- No prompt text, hidden states, logits, weights, per-token rows, per-prompt
  rows, or raw tensors were persisted. Retry under this protocol is forbidden.

This is E1 capture evidence only. It establishes no mechanism, neuron-basis,
cross-model transfer, fresh-prompt generalization, replication, scaling,
allometry, resonance, savings, atlas-admission, or product-readiness claim.

## Exact source binding

| Field | Frozen value |
| --- | --- |
| One-shot run ID | `pythia410m-inkling2-mini-module-tap-capture-20261227-v3` |
| Capture package ID | `inkling2-module-tap-capture-21f3d493-1bb7-4f99-9640-10892fe66053` |
| Capture protocol | `neural_geometry_inkling2_module_tap_capture_protocol_v3` |
| Protocol canonical SHA-256 | `29a639ba504ec6b9f6f907a30695df2c8983a2578ddd88be88a829c24ea10bb9` |
| Protocol file SHA-256 | `004f386eb2b6db1ffa27f1c4b5a4f5a4ed0151d9a0257f5d6564a4daa51f6bb4` |
| Model | `Inkling-2-Mini-oQ4e-mtp`, 15 checkpoint files, `16,873,811,514` bytes, all digests verified |
| Host / runtime | local Apple M1 Max host, macOS 26.2 arm64; Python `3.11.18`, oMLX `0.8.9` |
| Attempt window | `2026-12-28T06:47:30.988292Z` → `2026-12-28T07:00:25.188850Z` |
| Timings | model load `4.220 s`; determinism `60.282 s`; generation `540.902 s`; 16 prompts; 22,112 active tokens |
| Attempt receipt SHA-256 | `88f02412e9ff98bdb47c238eb8166883939161f8cb4afe88a220a98c27fee739` |
| Run log SHA-256 | `9154afc2f1f7e8df9defcd964e417286a13904ac0cbcceb0759b85fbd88a690e` |
| Exit code file SHA-256 | `9a271f2a916b0b6ee6cecb2426f0b3206ef074578be55d9bc94f6f3fe3ab86aa` |
| M1 Max package dir | `~/neural-geometry-lab/runs/2026-12-28-inkling2-module-tap-capture-v3/package` |
| M5 Max copy | `$NG_LAB_ROOT/reports/2026-12-28-inkling2-module-tap-capture-v3/package` |

Exact command run on the M1 Max (via `run_one_shot_v3.sh`; stdout/stderr captured
to `run.log`):

```sh
cd "$HOME/neural-geometry-lab/code/neural-geometry"
PYTHONPATH=src "$HOME/.omlx/bin/omlx-cluster-python" -m neural_geometry.inkling2_module_tap_capture_v3 \
  --repo-root "$HOME/neural-geometry-lab/code/neural-geometry" \
  --model-dir "$HOME/.omlx/models/Inkling-2-Mini-oQ4e-mtp" \
  --output-dir "$HOME/neural-geometry-lab/runs/2026-12-28-inkling2-module-tap-capture-v3/package" \
  --attempt-receipt "$HOME/neural-geometry-lab/runs/2026-12-28-inkling2-module-tap-capture-v3/attempt-receipt.json" \
  --failure-receipt "$HOME/neural-geometry-lab/runs/2026-12-28-inkling2-module-tap-capture-v3/failure-receipt.json" \
  --authorize-inkling2-module-tap-capture-one-shot-v3 \
  > "$HOME/neural-geometry-lab/runs/2026-12-28-inkling2-module-tap-capture-v3/run.log" 2>&1
```

The owner authorized this one-shot through an OpenChamber UI approval page before
execution. The oMLX server model was unloaded before the capture and reloaded
afterwards (`loaded: true`); the capture itself loads the checkpoint in-process.
The run exited `0` and wrote no failure receipt.

## Capture package files

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `inkling2_module_tap_capture_plan.json` | 7,912 | `3564652e6cad2b96d0cbf50b6c039c0f96b02b19b2addde6a439d967619d14bd` |
| `inkling2_module_tap_capture_visit_vectors.jsonl` | 9,081,362 | `1957c785eb925174e3204427b5d8011d4ba9e243b6573306b86e0182ed1c3d40` |
| `inkling2_module_tap_capture_summary.json` | 2,096 | `0109b5811723d1569edc8f6aa7b725109a210c11fc7b18b9d0c17a02a27e4b64` |
| `inkling2_module_tap_capture_manifest.json` | 3,730 | `05357c2b95a3977b8801817ccf89856d469f571eb1e5a865a4423a2f21e547f8` |

## Validation

`--validate-package` was run on the M1 Max against the published package
(exit `0`) and again on the M5 Max against the preserved copy (exit `0`):

```sh
uv run ng-run-inkling2-module-tap-capture-v3 \
  --repo-root . \
  --protocol protocols/measurement_contracts/neural_geometry_inkling2_module_tap_capture_protocol_v3.json \
  --validate-package $NG_LAB_ROOT/reports/2026-12-28-inkling2-module-tap-capture-v3/package
```

The validation report records: `valid: true`, `group_count: 2`,
`visit_state_count: 49`, `prompt_count: 16`, `active_token_count: 22112`,
`min_prompt_token_count: 1381`, `max_prompt_token_count: 1383`,
`sliding_window_size: 1024`, `all_prompts_exceed_sliding_window: true`,
`measured_vector_count: 285`, `abstained_vector_count: 5`,
`not_applicable_count: 4`, `routing_observation_count: 768`,
`aggregate_observation_count: 480`,
`attention_head_observation_count: 2304`,
`attention_row_measured_head_observation_count: 2280`,
`attention_row_abstained_head_observation_count: 24`,
`expert_contribution_observation_count: 12288`,
`mlp_neuron_visit_count: 96`,
`mlp_neuron_expert_observation_count: 12288`, `authorization_consumed: true`,
`capture_complete: true`, `scientific_claim_ready: false`.

The preserved `validate-package.json` from the M1 Max has SHA-256
`7a498772a42548481b285a07c4360d4253833888a6b4857b7a036de4d2574566`.

## Descriptive neuron/head observations (E1, descriptive only)

These are direct readouts of the stored aggregates. They are descriptive under
one observer frame and support no mechanism or neuron-basis claim.

- **State continuity:** all three state taps and `moe_routing` match the
  preserved v2 package dictionary-for-dictionary (identical measured/abstained
  statuses, vectors, scale fits, and routing aggregates).
- **Attention heads:** `2,304` head-visit aggregates across 48 visits. At visit
  0, the top head by mean gated output norm is head `1` in both groups, and the
  maximum mean contribution share is `0.083606` in both groups. Across the 48
  visits, head `10` (6 visits) and head `3` (6 visits) most often rank first in
  the positive group; head `3`, `14`, `16`, `8`, and `10` each rank first on 5
  visits in the shuffled-label control group.
- **Expert contributions:** every visit has exactly `64` selections (8 prompts
  × top-8) across `8–13` unique experts per visit in the positive group and
  `8–14` in the shuffled-label control group.
- **Attention rows:** `2,280` of `2,304` head-visits passed the weighted-value
  equivalence check (`max_absolute_difference <= 0.01`). The `24` abstentions
  were all on sliding-window visits:
  - `long_context_compass_cycle_v0`: visit 0 (layer 0, heads `2, 3, 4, 12,
    20`); visit 1 (layer 1, heads `12, 14, 15`); visit 4 (layer 4, head `6`);
    visit 6 (layer 6, head `19`); visit 13 (layer 13, head `22`); visit 24
    (layer 12, head `5`); visit 37 (layer 13, heads `21, 23`).
  - `long_context_compass_cycle_shuffled_labels_v0`: visit 0 (layer 0, heads
    `2, 3, 4, 12, 20`); visit 6 (layer 6, heads `11, 15, 20, 21`); visit 12
    (layer 12, head `21`).
  - Every abstained head failed on all 8 prompts of its group; observed
    maximum absolute differences were `0.0104–0.0309`, above the frozen `0.01`
    tolerance. All full-attention visits (`layers 5, 11, 17, 23`) passed for
    every head. The tolerance was not changed after the fact, and abstained
    cells are excluded, never imputed.
- **MLP neurons:** per-visit mean active-neuron count ranges `4,481.0–4,716.125`
  (positive group) and `4,487.625–4,729.25` (shuffled-label control); mean
  activation entropy ranges `7.485–7.911` and `7.485–7.915` nats. At visit 0,
  the global top neuron is expert `43`, neuron `45` (`activation_max =
  2.640625`, positive in all 8 prompts) in both groups.

## Limitations and claim boundaries

- This is a single authorized E1 aggregate capture over two prompt groups (one
  positive, one shuffled-label control) of the frozen long-context family.
- The `24` attention-row abstentions are by-design abstentions under the
  frozen `0.01` equivalence tolerance; they do not invalidate the package, and
  no threshold was tuned to admit them.
- Per-head and per-neuron aggregates are descriptions under one observer frame,
  not causal attributions and not a reproduction of Goodfire's neuron-based
  attention work (which used a different checkpoint).
- The one-shot is consumed. No retry, refit, or reopening is permitted under
  this protocol; the four sealed `letters` replication groups remain sealed.
- Diagnostics v3 and Neural Atlas v5 ingestion of the neuron/head aggregate
  package are not implemented in this increment and do not require rerunning the
  capture.

## OFS scientific bundle artifact (2026-12-28)

The executed capture is now carried as a real OFS scientific bundle artifact:

- Bundle fixture: `invariantcomputer/fixtures/neural-atlas-bundle.m4-neuron-head.v1.json` (569,338 bytes, SHA-256 `e524a1df110e020215998bf201c687301bcb54362857488e826fec12ff5ac3d7`), bundle ID `stratum-stage0-ofs-l4-inkling2-folio-spine-neuron-head-v3-m4`, digest profile `OFS_BUNDLE_DIGEST_V1_M4_NEURON_HEAD`, canonical manifest SHA-256 `c5d0f5ce5d56a4677f5012fdf0a57f45a034b7f99869b69399194998963e7a01`, 10 neural receipts, 8 limitations.
- Schema: additive proto field `NeuralHeadCaptureSummary neuron_head_capture = 20` on `NeuralAtlasScientificBundle`; the M4 digest preimage extends M3 with `packageId`, `oneShotRunId`, `protocolCanonicalSha256`, `packageManifestSha256`, `sourceCommit`, and `groupCount:measured:abstained:attentionRowMeasured:attentionRowAbstained`. Receipt recordType `NeuronHeadCaptureReceiptV1` is allowed at E1.
- Validators: Go runtime (`invariantcomputer/runtime/internal/scientificbundle/import.go`) and Swift `ICWorkspace` (`RuntimeSessionModels.swift`) enforce strict decoding and the M4 digest profile. Go test `TestRepositoryM4NeuronHeadScientificBundleFixtureAndTamperRejection` passes; Swift test `m4NeuronHeadBundleValidates` passes.
- InvariantOS Neural Atlas prototype (`worldset-os` commit `f2ecfe7`) embeds the M4 bundle as `prototype/neural-atlas-bundle.v1.json` / `prototype/index.html` and renders `neuronHeadCapture` in the Horizon workbench; `verify_neural_atlas_mode.mjs` passes with manifest `c5d0f5ce5d56…7a01 (MATCH)` and `2280/2304` attention-row heads measured.
- Preserved copy of the bundle: `$NG_LAB_ROOT/reports/2026-12-28-inkling2-module-tap-capture-v3/neural-atlas-bundle.m4-neuron-head.v1.json`.
- Claim boundary: this remains E1 aggregate capture evidence; the bundle adds no scientific claim.
