# Inkling-2-Mini per-token observer frame v4, OFS JetStream streaming, and OFS M4 attestation engineering plan

Date: 2026-12-28
Status: `IMPLEMENTED_SOFTWARE_ONLY_NOT_EXECUTED_NOT_AUTHORIZED`
Predecessor capture: `neural_geometry_inkling2_module_tap_capture_protocol_v3`
(one-shot executed 2026-12-28, exit 0, package
`inkling2-module-tap-capture-21f3d493-1bb7-4f99-9640-10892fe66053`, consumed, no retry)
Predecessor review:
[`../reviews/inkling2-neuron-head-tap-capture-v3-result-review-2026-12-28.md`](../reviews/inkling2-neuron-head-tap-capture-v3-result-review-2026-12-28.md)
M4 scientific bundle:
`invariantcomputer/fixtures/neural-atlas-bundle.m4-neuron-head.v1.json`
(`OFS_BUNDLE_DIGEST_V1_M4_NEURON_HEAD`, canonical manifest
`c5d0f5ce5d56a4677f5012fdf0a57f45a034b7f99869b69399194998963e7a01`)

## Goal

Move from the v3 final-token aggregate capture to a bounded, position-resolved
observer frame and stream per-visit observations to the OFS event path while a
forward pass is running, without breaking the frozen v1/v2/v3 contracts or the
no-raw-payload rule. The plan has four parts:

1. choose a bounded per-token/per-position question so we do not persist
   ~1M unlabelled position-visit rows;
2. freeze a new observer frame, protocol v4, and runtime overlay v4 that reduces
   per position inside the existing hooks (software and fake-runtime tests only);
3. add a bounded-queue streaming sink that emits per-visit aggregate events to
   the OFS JetStream event path with an explicit backpressure policy and
   sequencing receipts; and
4. extend `ofs-runtime` scientific-bundle attestation to M3/M4 (and the new
   receipt types) so OFS Core accepts the M4 bundle.

## Boundary

In scope:

- neural-geometry:
  - new observer-frame identifier and frozen v4 capture protocol JSON;
  - `src/neural_geometry/inkling2_module_tap_runtime_v4.py` (in-memory overlay
    extending v3; no oMLX file modifications);
  - `src/neural_geometry/inkling2_module_tap_capture_v4.py` and CLI
    `ng-run-inkling2-module-tap-capture-v4`;
  - `src/neural_geometry/inkling2_ofs_event_stream.py` (bounded queue,
    background publisher, sequencing receipt);
  - fake-runtime tests only for all of the above;
  - governance/docs/ledger wiring for the new command and stage.
- ofs-runtime:
  - `runtime/src/ofs_runtime/scientific_bundle_attestation.py` M3/M4 support and
    receipt-type ceiling entries, plus tests and fixtures.
- invariantcomputer: no new schema change is required for this plan; M4 is
  already implemented and pushed (`invariantcomputer` `2f51ed6`).

Out of scope:

- any change to frozen v1/v2/v3 protocols, modules, tests, or the executed v3
  package;
- raw hidden states, raw activations, logits, weights, prompt text, per-token
  tensor dumps, or per-prompt rows in Git;
- steering or intervention (the hooks remain observation-only);
- model execution during implementation;
- any scientific claim upgrade (ceiling stays `E1`);
- reopening the sealed `letters` replication groups or the consumed v1/v2/v3
  one-shots.

## Non-goals

- No claim that per-position summaries identify mechanisms, neuron bases, or
  attention circuits. They remain descriptive under one observer frame.
- No real-time guarantee: the model forward is synchronous; streaming decouples
  I/O from the hook but the observation is still an aggregate of one forward
  pass, not a live token-generation trace.
- No change to the `InvariantComputer` native app or the M4 scientific bundle
  schema unless a later protocol needs a new field.

## Current facts (grounded)

- v3 capture ran 16 long-context prompts (`1,381–1,383` Inkling tokens, all
  above the `1024`-token sliding window) across 48 layer visits plus the
  visit-48 readout. State taps and `moe_routing` are bit-identical to the
  preserved v2 package.
- The v3 runtime hooks already receive whole-position tensors:
  `_pre` sees `q [1,24,L,128]`, `k`/`v [1,8,L,128]`, `rel [1,L,24,1024]`,
  `gate [1,L,3072]`, `sink [1,L,24]`; `_post` sees `out [1,24,L,128]`;
  `Inkling2MoE.unreduced` returns `z [T,8,2304]` and weights `[B,L,8]`; the
  module-global `_softcapped_swiglu` returns `[T*8,1152]`.
- The frozen observer frame is
  `inkling2_loop_oq4e_partial_block_sum_final_nonpadding_token`.
- OFS event path (`ofs-runtime/runtime/src/ofs_runtime/publisher.py`):
  - subject: `ofs.{environmentId}.{tenantId}.events.{eventType.lower()}`
    (`_subject`);
  - JetStream stream: `OFS_{environment}_{tenant}` uppercased with `-` replaced
    by `_` (`stream_name`);
  - stream subject filter: `ofs.{environment}.{tenant}.events.>` (`stream_subject`);
  - publishes compact sorted JSON with header `Nats-Msg-Id` = `event["eventId"]`;
  - events must satisfy `ofs_runtime/contracts.py` (`event["eventType"] ==
    event["payload"]["kind"]`); the publisher currently drains an outbox table.
- The scientific-bundle import is unary and whole-document:
  `ImportScientificBundleRequest { bytes bundle_json = 1; bool
  persist_to_workspace = 2; }`; Go `scientificbundle.Import` requires `1` byte
  to `1 MiB`, rejects unknown fields and forbidden raw markers, and verifies the
  canonical manifest digest over the complete bundle.
- `ofs-runtime` attestation
  (`runtime/src/ofs_runtime/scientific_bundle_attestation.py`) as of `ofs-runtime`
  commit `8c7043a` supports `OFS_BUNDLE_DIGEST_V1`, `OFS_BUNDLE_DIGEST_V1_M2`,
  `OFS_BUNDLE_DIGEST_V1_M3_FOLIO`, and `OFS_BUNDLE_DIGEST_V1_M4_NEURON_HEAD`,
  validates the `folioSpine` and `neuronHeadCapture` sections fail-closed, and
  allows `NeuralFolioCartographyReceiptV1` and `NeuronHeadCaptureReceiptV1` at
  E1. At the time this plan was drafted it supported only
  `OFS_BUNDLE_DIGEST_V1` and `OFS_BUNDLE_DIGEST_V1_M2`, had no M3/M4 preimage
  lines, and its `RECORD_TYPE_CEILINGS` lacked those two receipt types; the
  plan-time baseline `cd ofs-runtime/runtime && uv run pytest
  tests/test_scientific_bundle_attestation.py -q` observed `62 passed, 1 failed`
  (`test_adapter_package_requirement_and_core_identity_are_not_poisoned`,
  environment/pre-existing), and after `8c7043a` it observes `64 passed, 1 failed`
  (same pre-existing failure).
- Local NATS server listens on `*:4222`; `nats-py>=2.10,<3` is a dependency of
  `ofs-runtime` and importable in its uv environment, but is not installed in
  `neural-geometry/.venv` or the M1 Max `~/.omlx/bin/omlx-cluster-python`.

## Method and gate alignment constraints (from the 2026-12-28 reassessment)

The full evidence is in
[`../reviews/inkling2-scientific-gate-and-method-alignment-reassessment-2026-12-28.md`](../reviews/inkling2-scientific-gate-and-method-alignment-reassessment-2026-12-28.md).
The constraints that bind v4:

- **Metric-basis naming (F1).** The Inkling state vector is
  `[PSE_v1, Spearman_fidelity, LGD_v1, neighbor_edge_recall]`. Only `PSE_v1`
  and `LGD_v1` are metrics defined by `protocols/metric_contracts/sno_formal_metrics_v1.json`;
  `Spearman_fidelity` and `neighbor_edge_recall` are experiment-specific
  observables, while `PS_v1`, `SO_v1`, and `LGDisc_v1` are not computed.
  v4 protocols and reports must call it the **Inkling four-observable vector**
  and carry these explicit fields:
  - `metric_basis_name = "inkling_four_observable_vector_v1"`
  - `metric_basis_components = ["PSE_v1", "Spearman_fidelity", "LGD_v1", "neighbor_edge_recall"]`
  - `formal_metric_contract_components = ["PSE_v1", "LGD_v1"]`
  - `experiment_specific_components = ["Spearman_fidelity", "neighbor_edge_recall"]`
  - `formal_metric_contract_metrics_not_computed = ["PS_v1", "SO_v1", "LGDisc_v1"]`
  - `scale_fit_rule = "least_squares_dot_expected_observed_over_dot_observed_observed_per_prompt_set_and_state"`
- **Scale-fit policy (F2).** The Inkling vector estimates its distance scale on
  the same expected/observed evaluation pairs, whereas the formal metric
  contract requires disjoint calibration support and forbids evaluation-support
  scale fitting. v4 keeps the Inkling estimator for continuity with v2/v3 state
  vectors and records the difference explicitly. A successor Inkling *experiment*
  contract may adopt disjoint calibration support, but that is a separate
  protocol and one-shot.
- **G4/G5 experiment-contract findings (F3, F4).** The unenforced
  `require_structured_subgroup_beats_all_controls` field and the undefined
  `direct_replay_error` clause belong to the Inkling G4/G5 experiment contract,
  not to the v4 capture. v4 must not inherit them as satisfied gates; any
  successor experiment contract must enforce or remove them.
- **Deeper-data gate (F5, F6).** v3's neuron/head data had no scientific gate
  and its attention-row equivalence tolerance (`0.01` absolute) left 24 of 2,304
  head-visits abstained. v4 declares its primary question and candidate gate in
  §1.4 and must freeze the equivalence criterion before the one-shot.

## Assumptions

- The per-token question of interest is the comparison across three kinds of
  positions: the concept/label region near the start of the prompt, the
  sliding-window boundary relative to the final token, and the final token
  itself — plus full-coverage position bins.
- A package row of ~1–2 MB per group (aggregate-only) is acceptable outside
  Git; raw tensors are not.
- The capture process can serialize small aggregate events without stalling the
  model thread (<< 1 ms per event); serialization and network I/O run in a
  background thread.
- OFS-side processing of streamed events may be an external consumer
  (or a new OFS ingestion contract); the scientific bundle remains the attested
  artifact.

## Evidence class

`PAYLOAD_FREE_ENGINEERING_PLAN_AND_FAKE_RUNTIME_CONFORMANCE_ONLY` for
software and tests. Any future live capture remains `E1` aggregate evidence at
most. No scientific claim is authorized by this plan.

## Part 1 — Per-token question selection (bounded)

### 1.1 Raw position count (why we must stratify)

At 16 prompts × 48 visits × ~1,382 positions, capturing every position would
produce `16 × 48 × 1,382 = 1,061,376` position-visit observations per run before
any metric multiplicity. We reject the full position grid for v4.

### 1.2 Proposed bounded design: 11 strata per visit

Prompt family facts: two prompt sets × 8 prompts, `1,381–1,383` Inkling tokens,
8-point compass cycle, concept relation near the beginning, final token at
`L - 1`, sliding window `1024`, so for a final-token query the sliding window
boundary is at positions `L - 1024` and `L - 1024 - 1`.

For a prompt of token length `L`, define 11 strata per visit:

| Stratum | Definition | Purpose |
| --- | --- | --- |
| `bin_0` … `bin_7` | 8 contiguous equal-width bins: position `i` in `bin_{floor(8*i/L)}` | full-coverage position profile; every position belongs to exactly one bin |
| `early_label_prefix` | positions `0 .. min(31, L-1)` | concept relation and instruction region |
| `window_boundary` | positions `{L-1025, L-1024, L-1023}` clamped to `[0, L-1]` | just outside / at / just inside the final-token sliding window |
| `final_token` | position `L-1` | continuity with v3 |

Named probes overlap `bin_0`/`bin_7` by construction and are reported as
explicit probe aggregates; the 8 bins remain a complete partition.

Persisted stratum rows: `2 groups × 48 visits × 11 strata = 1,056` rows
(aggregated over the 8 prompts per group), versus `1,061,376` raw
position-visit observations.

### 1.3 Per-stratum observation record (proposed)

For each `(group, visit, stratum)`, persist only aggregates:

- `stratum_name`, `position_count_total` (sum across prompted positions),
  `prompt_count` (8);
- attention heads: mean/max over positions and prompts of `output_norm`,
  `gated_output_norm`, `gate_sigmoid_mean`, `sink_logit`, `q_norm`, `k_norm`,
  `v_norm`; `top_heads` (top 5 by mean gated output norm, with per-head means);
  `max_contribution_share_mean`, `min_contribution_share_mean`;
- expert contributions: `selection_counts[128]` (dense integer counts across
  positions), `selection_share[128]`, `mean_router_weight[128]`,
  `mean_effective_weight[128]`, `unique_expert_count`,
  `max_selection_share`;
- MLP neurons: `active_neuron_count_mean/max`, `activation_entropy_nats_mean/max`,
  `top_neurons` (top 5 global per stratum with expert index, neuron index,
  activation max/mean, positive occurrence count);
- attention rows: for the three probe strata only (`early_label_prefix`,
  `window_boundary` at position `L-1024`, `final_token` at `L-1`), the same
  per-head row summary as v3 (entropy, sink probability, top-1/top-5 shares,
  mass beyond window, attended distance, equivalence max Δ, status). The 8 bins
  carry `NOT_APPLICABLE_BIN_STRATUM` and no row stats.

Explicit cost control: attention-row reference recomputation is only performed
for the 3 probe positions (3 × 24 heads × 48 visits × 16 prompts = 55,296
head-rows, 3× the v3 count) rather than for every position. If a preflight
benchmark on one prompt exceeds a frozen time budget, the protocol must be
revised before the one-shot rather than trimming at run time.

### 1.4 Primary question and candidate gate (to freeze before implementation)

**Primary question Q1.** At each of the 48 layer visits, how do the
aggregate attention-head, expert-selection, and MLP-neuron signatures at the
concept-label prefix (`early_label_prefix`), the sliding-window boundary
(`window_boundary`), and the final token (`final_token`) differ between the
coherent long-context compass-cycle prompts and their matched shuffled-label
control, and how do those three probes compare with the full-coverage position
bins?

**Bounded test design.** The two prompt sets are paired by template position:
`positive_i` and `shuffled_i` for `i = 0..7`. For each statistic
`(visit ∈ 0..47, stratum ∈ 11, metric ∈ 4)` compute the paired difference
`d_i = positive_i - shuffled_i`, the statistic `T = mean(d_i)`, and the exact
two-sided sign-flip permutation distribution over all `2^8 = 256` sign
assignments (`p = (1 + #{|T*| >= |T_obs|}) / (256 + 1)`). The smallest
achievable p-value is `1/257 ≈ 0.003891`.

**Candidate gate configuration (proposed; requires owner approval).**
- Primary statistics family: 48 visits × 11 strata × 4 metrics = 2,112
  statistics, where the 4 metrics are:
  1. top-head gated output norm mean (head concentration),
  2. unique expert count (routing diversity),
  3. mean active-neuron count (MLP sparsity),
  4. mean activation entropy in nats (MLP spread).
- Family-level test statistic: `max_abs_T = max over the 2,112 statistics of |T|`;
  family p-value is the same sign-flip p-value computed on `max_abs_T`
  (FWER control by the max statistic, 256 exact draws). This avoids the
  Holm-Bonferroni impossibility that a family larger than 12 cannot reach
  `0.05` when the minimum p is `1/257`.
- Candidate gate: `global_significance_pass = family_p_value <= 0.05`.
  Per-cell effect sizes, ranks, and the three probe-vs-bin contrasts are
  mandatory descriptive outputs regardless of the gate outcome.
- This is an E1 capture gate only: passing it would establish a difference
  between the two frozen prompt groups on the declared observer frame, not a
  mechanism, neuron basis, or confirmatory scientific claim. Any confirmatory
  claim requires a separately versioned experiment contract and one-shot.

If the owner does not want an inferential gate, v4 remains descriptive E1 and
reports all 1,056 stratum rows without a pass/fail conclusion. If the 8-bin-only
fallback is chosen, the family shrinks to 48 × 8 × 4 = 1,536 statistics and
attention-row probe rows are omitted (`768` stratum rows).

## Part 2 — Observer frame, protocol v4, and runtime overlay v4

### 2.1 New observer frame and protocol

Proposed exact identities (not frozen until reviewed):

- Observer frame ID: `inkling2_loop_oq4e_position_stratified_partial_block_sum_v1`
- Protocol file:
  `protocols/measurement_contracts/neural_geometry_inkling2_module_tap_capture_protocol_v4.json`
- `schema_version`: `sno.neural_geometry_inkling2_module_tap_capture_protocol.v4`
- `protocol_id`: `neural_geometry_inkling2_module_tap_capture_protocol_v4`
- `authorization_flag`: `--authorize-inkling2-module-tap-capture-one-shot-v4`
- `reserved_run_id`: `pythia410m-inkling2-mini-module-tap-capture-20261228-v4`
- All eight `authorization` flags `false`; `status =
  CONTRACT_READY_EXECUTION_NOT_AUTHORIZED`; `scientific_claim_ready = false`.
- `supersedes_protocol`: v3 (canonical `29a639ba…`, file `004f386e…`,
  consumed package `inkling2-module-tap-capture-21f3d493-1bb7-4f99-9640-10892fe66053`,
  `reopens_consumed_split = false`); predecessor bindings keep v1/v2/full-model
  capture entries.
- Tap ids (`9`): `visit_entry`, `post_attention`, `post_mlp`, `moe_routing`,
  `attention_heads`, `expert_contribution`, `attention_rows`, `mlp_neurons`,
  `position_strata`.
  - State: `145` tap-visits/group; aggregate: `6 × 48 = 288` tap-visits/group;
    total `433` tap-visits/group; package `2` groups.
  - `position_strata` observations: `48 × 11 = 528` stratum rows/group;
    determinism compares `433` tap-visits.
- New tap-protocol fields: `position_bin_count = 8`,
  `early_label_prefix_tokens = 32`, `position_stratum_names = [bin_0..bin_7,
  early_label_prefix, window_boundary, final_token]`,
  `position_stratum_count = 11`, `position_stratum_rows_per_group = 528`,
  `attention_row_probe_strata = [early_label_prefix, window_boundary,
  final_token]`, `position_strata_row_schema_version =
  sno.inkling2_position_strata_summary.v1`.
- Metric-basis alignment fields (see the reassessment above):
  `metric_basis_name = "inkling_four_observable_vector_v1"`,
  `metric_basis_components = ["PSE_v1", "Spearman_fidelity", "LGD_v1",
  "neighbor_edge_recall"]`, `formal_metric_contract_components = ["PSE_v1",
  "LGD_v1"]`, `experiment_specific_components = ["Spearman_fidelity",
  "neighbor_edge_recall"]`,
  `formal_metric_contract_metrics_not_computed = ["PS_v1", "SO_v1",
  "LGDisc_v1"]`, `scale_fit_rule =
  "least_squares_dot_expected_observed_over_dot_observed_observed_per_prompt_set_and_state"`.
- Candidate analysis gate fields: `primary_question_id = "Q1"`,
  `sign_flip_exchangeable_units = 8`, `sign_flip_assignments = 256`,
  `primary_metric_family_size = 2112`, `primary_gate_statistic =
  "max_abs_paired_mean_difference"`, `primary_gate_alpha = 0.05`,
  `global_significance_pass_is_capture_gate_only = true`.
- Package remains four aggregate-only files (same role filenames as v3):
  `inkling2_module_tap_capture_plan.json`,
  `inkling2_module_tap_capture_visit_vectors.jsonl`,
  `inkling2_module_tap_capture_summary.json`,
  `inkling2_module_tap_capture_manifest.json`; each group row gains
  `position_strata`, plus counts
  `position_stratum_observation_count = 528` and
  `attention_row_probe_observation_count = 144` (`48 × 3`).

### 2.2 Runtime overlay v4

File: `src/neural_geometry/inkling2_module_tap_runtime_v4.py`
Class: `InklingModuleTapSessionV4(InklingModuleTapSessionV3)`
Schema: `sno.inkling2_module_tap_runtime.v4`

Behavior:

- Reuse v3's class/instance patch machinery (layer `__call__`, `_pre*`,
  `_post*`, `Inkling2MoE.route`, module-global `_softcapped_swiglu`) and its
  restoration guarantees.
- Define pure helpers:
  - `_position_strata(length)` returning the 11 stratum name → integer position
    indices (8 equal-width bins plus the three named probes as above);
  - `_reduce_head_stratum(out, gate, positions)` → per-stratum head statistics;
  - `_reduce_expert_stratum(route_outputs, effective_weights, expert_indices,
    position_route_rows)` → per-stratum expert selection counts/weights/norms;
  - `_reduce_mlp_stratum(activation_rows, expert_indices, position_rows)` →
    per-stratum active counts/entropy/top neurons;
  - `_reduce_position_strata(...)` composing the above into a payload-free
    per-visit dict.
- `_pre` captures the v3 final-token slices as before and additionally computes
  per-stratum `q_norm`/`k_norm`/`v_norm`/`gate_sigmoid` reductions (small
  arrays only; full per-position tensors are not retained).
- `_post` retains the v3 final-token `attention_output`, `expert_route_outputs`,
  `expert_route_weights`, and `mlp_activation_rows`; additionally computes the
  per-stratum reductions and stores them under
  `sink[visit]["position_strata"]`.
- Memory rule: no `[L, …]` tensor may remain reachable from the session sink
  after the visit's tap returns. The v3 `k`/`v` full-sequence arrays remain
  retained only as needed by the final-token attention-row check, or may be
  reduced in-hook in a later optimization.
- `run_forward` verifies the new `position_strata` key exists for visits
  `0..47` and is `None` at visit `48`.

### 2.3 Capture v4

File: `src/neural_geometry/inkling2_module_tap_capture_v4.py`
CLI: `ng-run-inkling2-module-tap-capture-v4`

- Reuse `tap_v2.compute_v2_vectors` for state vectors and `moe_routing` (same
  recording-proxy pattern as v3) and v3's `_NeuronHeadGroupAccumulator` for the
  four v3 aggregate sections.
- Add `_PositionStratumGroupAccumulator` fed from each prompt's raw visit
  entries; it aggregates the 11 strata across the 8 prompts into the schema
  above.
- Protocol validation v4: same delegation pattern as v3 (`_load_predecessor_protocol`
  validates the frozen v2 predecessor, then checks shared blocks, canonical v4
  digest, v4-specific tap protocol and package contract fields). It must not
  reopen v3.
- Determinism check v4: compares all 433 tap-visits (v3 385 plus 48
  `position_strata` visits) with `max_absolute_difference == 0.0`,
  `routing_identical == true`, `expert_route_weights_identical == true`.
- Activation first CLI: refusal without the v4 flag, exit `1`, before any path,
  protocol, model-directory, model-load, or output access.
- Exact package validation, ingestion (`load_inkling2_module_tap_package_v4`),
  attempt/failure receipts, manifest written last, no prompt text/raw payload.
- Tests (fake numpy runtime only, no `mlx`/`omlx`, no model):
  - `tests/test_inkling2_module_tap_runtime_v4.py`
  - `tests/test_inkling2_module_tap_capture_v4.py`
  - cover: stratum construction for lengths 1381/1382/1383, exact bin coverage,
    probe positions, v3 compatibility, reduction correctness against hand-computed
    values, sorted-rows and unsorted-rows mappings, restoration on exception,
    memory/sink key discipline (no full per-position tensor retained), protocol
    validation, refusal, end-to-end fake capture, determinism failure,
    attention-row equivalence failure, tamper rejection, truncation/abstention.
- Planned validation commands (after implementation):
  - `uv run pytest tests/test_inkling2_module_tap_runtime_v4.py tests/test_inkling2_module_tap_capture_v4.py -q`
  - `uv run ng-run-inkling2-module-tap-capture-v4 --validate-protocol`
  - refusal command without the flag with nonexistent paths
  - `uv run ng-validate-project-governance --repo-root .`
  - `uv run python scripts/validate_stage.py inkling2-neuron-head-taps-v4`

## Part 3 — Streaming sink on the OFS JetStream event path

### 3.1 Event contract (proposed)

One event per completed layer visit per prompt: `16 prompts × 48 visits = 768`
events. `eventType` and `payload.kind` both `INKLING2_TAP_VISIT_AGGREGATE`.

```
{
  "schemaVersion": "sno.inkling2_tap_visit_event.v1",
  "eventId": "<uuid4>",
  "eventType": "INKLING2_TAP_VISIT_AGGREGATE",
  "environmentId": "<environment>",
  "tenantId": "<tenant>",
  "occurredAt": "<RFC3339 UTC>",
  "producer": {
    "system": "neural-geometry",
    "protocolId": "neural_geometry_inkling2_module_tap_capture_protocol_v4",
    "protocolCanonicalSha256": "<64 hex>",
    "oneShotRunId": "pythia410m-inkling2-mini-module-tap-capture-20261228-v4",
    "packageAttemptId": "<uuid>"
  },
  "sequence": {"index": 1, "total": 768},
  "previousEventId": null,
  "group": {"groupId": "...", "role": "...", "promptIndex": 0},
  "visit": {"visitIndex": 0, "layerIndex": 0, "loopPass": 0, "slidingWindow": true},
  "payload": {
    "kind": "INKLING2_TAP_VISIT_AGGREGATE",
    "attentionHeads": {"topHeads": [], "maxContributionShareMean": 0.0, "minContributionShareMean": 0.0},
    "expertContribution": {"topExperts": [], "uniqueExpertCount": 0, "maxSelectionShare": 0.0},
    "attentionRows": {"measuredHeadCount": 0, "abstainedHeadIndices": [], "equivalenceMaxAbsoluteDifference": 0.0},
    "mlpNeurons": {"activeNeuronCountMean": 0.0, "activeNeuronCountMax": 0, "activationEntropyNatsMean": 0.0, "topNeurons": []},
    "positionStrata": {"stratumCount": 11, "topHeadsByStratum": {}, "expertUniqueByStratum": {}, "activeNeuronsByStratum": {}}
  }
}
```

Rules:
- No prompt text or prompt-text hash, no hidden state, logit, weight, tensor,
  per-token tensor row, or raw activation; the forbidden-marker list from
  `invariantcomputer/runtime/internal/scientificbundle` applies verbatim.
- `payload.kind == eventType` (required by `ofs_runtime/contracts.py`).
- Each event has a strictly increasing `sequence.index` starting at 1; the
  final event has `index == total`. A local `eventChainSha256` is computed over
  ordered `f"{eventId}:{payloadSha256}"` lines and recorded in the capture
  plan/summary/manifest as `ofs_stream_receipt`.
- Event size cap: `64 KiB`; total stream size is bounded (~768 × a few KB).

### 3.2 Queue, publisher, and backpressure policy (frozen values to review)

New module: `src/neural_geometry/inkling2_ofs_event_stream.py`.

- Bounded queue: `maxsize = 64` events (`queue.Queue`), created once per run.
- Hook-side emit: build the aggregate dict and call
  `queue.put(event, timeout=backpressure_timeout_seconds)`; no network, JSON
  serialization, or disk I/O in the model thread.
- `backpressure_timeout_seconds = 5.0`.
- `backpressure_policy = "ABORT_CAPTURE_FAIL_CLOSED"`: if the queue is full for
  the full timeout, raise `TapEventBackpressureError`; `run_capture_v4` writes
  the failure receipt (`STREAM_BACKPRESSURE`) and publishes no package. Events
  are never silently dropped and the queue is never unbounded.
- Background `OfsJetStreamTapPublisher` thread:
  - connects to `NATS_URL`;
  - derives subject/stream with the same rules as
    `ofs_runtime.publisher._subject` / `stream_name`: subject
    `ofs.{environmentId}.{tenantId}.events.{eventType.lower()}` and stream
    `OFS_{ENVIRONMENT}_{TENANT}`;
  - publishes compact sorted JSON with header `Nats-Msg-Id: <eventId>`;
  - requires a JetStream ack for every event, recording `stream_seq`;
  - bounded retries (`3` attempts, backoff `1 s / 2 s / 4 s`); exhausting them
    raises `TapEventPublishError`, which also aborts the capture fail-closed;
  - tracks `published_count`, `acked_count`, `failed_count`,
    `first_stream_seq`, `last_stream_seq`, `first_event_id`, `last_event_id`,
    and `eventChainSha256`;
  - `close(timeout=30 s)` drains the queue, joins the thread, and verifies
    `acked_count == 768` before the package is written.
- Capture package plan/summary/manifest gains `ofs_stream_receipt` with the
  publisher receipt and `stream_required = true`. A stream failure is a capture
  failure, not a warning.

### 3.3 Environment reality and deployment choices

- The local NATS server is running on port `4222`.
- `nats-py>=2.10,<3` is installed in the `ofs-runtime` uv environment and
  importable there, but is not installed in `neural-geometry/.venv` or the M1
  Max oMLX Python. Three options for the live run:
  1. (Preferred) Capture writes append-only event spool files under
     `NG_LAB_ROOT` on the M1 Max; a small relay on a host with `nats-py`
     (or a later packaged dependency) tails and publishes them to JetStream with
     `Nats-Msg-Id` idempotency. The capture still enforces its bounded queue and
     fails closed if the spool writer cannot keep up.
  2. Install `nats-py` into the capture environment (requires owner approval;
     changes the frozen oMLX Python environment).
  3. Publish from a process that imports the capture runtime and has `nats-py`
     on a host with NATS connectivity.
- OFS-side consumption: `publisher.py` currently drains an outbox table, and no
  endpoint exists for arbitrary capture events. A real integration should add a
  typed OFS observation event contract and consumer (or an outbox write API)
  rather than bypassing validation with a direct publish. The event contract
  above is the input to that review; the scientific bundle remains the attested
  artifact and is imported unary after the forward completes.

### 3.4 Validation path

- Unit tests with a fake JetStream client and fake clock:
  - sequence ordering `1..768`, `payload.kind == eventType`, `Nats-Msg-Id ==
    eventId`, subject and stream names equal the `ofs_runtime.publisher` helpers;
  - forbidden-marker scan and event size cap;
  - deterministic `eventChainSha256`;
  - queue saturation raises `TapEventBackpressureError`, capture aborts, failure
    receipt exists, no package;
  - publisher transient failure retries then aborts; permanent failure aborts;
  - no `mlx`/`omlx` import and no model load.
- Planned commands:
  - `uv run pytest tests/test_inkling2_ofs_event_stream.py tests/test_inkling2_module_tap_capture_v4.py -q`
  - integration against local NATS only in a separately authorized test, never
    in routine validation (routine tests use fakes).

## Part 4 — Extend `ofs-runtime` attestation to M3/M4

Target: `ofs-runtime/runtime/src/ofs_runtime/scientific_bundle_attestation.py`

Required changes:

1. Add constants:
   - `DIGEST_PROFILE_V1_M3_FOLIO = "OFS_BUNDLE_DIGEST_V1_M3_FOLIO"`
   - `DIGEST_PROFILE_V1_M4_NEURON_HEAD = "OFS_BUNDLE_DIGEST_V1_M4_NEURON_HEAD"`
2. Add receipt ceilings to `RECORD_TYPE_CEILINGS`:
   - `"NeuralFolioCartographyReceiptV1": "E1"`
   - `"NeuronHeadCaptureReceiptV1": "E1"`
3. Extend `canonical_manifest_digest(bundle)` byte-for-byte with
   `invariantcomputer` Go `CanonicalManifestDigest`:
   - M2 lines for `M2`, `M3`, `M4`;
   - M3 lines for `M3`, `M4`: `folioSpine.atlasSha256`,
     `folioSpine.receiptSha256`, `f"{modelId}:{observerFrameId}:{len(folios)}"`;
   - M4 lines for `M4`: `packageId`, `oneShotRunId`,
     `protocolCanonicalSha256`, `packageManifestSha256`, `sourceCommit`,
     `f"{groupCount}:{measuredStateVectorCount}:{abstainedStateVectorCount}:{attentionRowMeasuredHeadObservationCount}:{attentionRowAbstainedHeadObservationCount}"`.
4. Extend bundle validation:
   - accepted profiles include M3 and M4;
   - M3 requires `folioSpine`; M4 requires `folioSpine` and `neuronHeadCapture`;
   - mismatch between profile and section presence is rejected;
   - validate `folioSpine` and `neuronHeadCapture` structure, digests, counts and
     bounded values, mirroring the Go runtime (schema, 64-hex digests, E1 stage,
     determinism `0.0`, routing flags, 2 groups × 48 visits, attention-row
     head totals, bounded top lists), and reject unknown fields/forbidden markers.
5. Tests:
   - `ofs-runtime/runtime/tests/test_scientific_bundle_attestation.py` currently
     loads the M2 sibling fixture; add the sibling M3 and M4 fixtures from
     `invariantcomputer/fixtures/neural-atlas-bundle.m3-folio.v1.json` and
     `...m4-neuron-head.v1.json`:
     - valid M3 and M4 attestation passes;
     - tampering with `folioSpine.atlasSha256`, `neuronHeadCapture.packageId`,
       counts, or digest fails;
     - profile/section mismatch fails;
     - unknown receipt types and forbidden markers fail;
     - existing V1/M2 tests remain unchanged.
   - Known baseline: `uv run pytest
     tests/test_scientific_bundle_attestation.py -q` currently reports `62
     passed, 1 failed` (pre-existing
     `test_adapter_package_requirement_and_core_identity_are_not_poisoned` in
     this environment); the new work must not mask or fix that test silently.
6. Validation commands:
   - `cd ofs-runtime/runtime && uv run pytest tests/test_scientific_bundle_attestation.py -q`
   - optionally `uv run python -c "from ofs_runtime.scientific_bundle_attestation import attest_scientific_bundle; ..."`
     against the sibling M4 fixture.

## Sequenced execution plan

| Stage | Deliverable | Model load? | Authorization needed? |
| --- | --- | --- | --- |
| 0 | Neuron/head visualizations in InvariantOS prototype (this increment) | no | no |
| 1 | `ofs-runtime` M3/M4 attestation extension + tests | no | no |
| 2 | Protocol v4 + runtime overlay v4 + capture v4 + fake-runtime tests | no | no |
| 3 | OFS JetStream streaming sink + fake NATS/JetStream tests | no | no |
| 4 | Full preflight: full pytest, governance, `--validate-protocol`, refusal, remote M1 Max preflight | no model access | no |
| 5 | One-shot v4 capture on the M1 Max (only if owner approves) | yes | explicit `--authorize-inkling2-module-tap-capture-one-shot-v4` via OpenChamber UI |
| 6 | Diagnostics v4 and Atlas v5 ingestion of the v4 package (separate increments) | no | no |

## Risks and rollback

| Risk | Control | Rollback |
| --- | --- | --- |
| Per-position code leaks raw tensors or blows memory | Reduce in-hook; sink key discipline test; forbidden-marker scan; payload-free only | Delete v4 module/protocol/tests; v3 package remains |
| Row explosion / slow attention rows | 11 bounded strata, 3 probe positions only, frozen time budget preflight | Fall back to bins-only before any authorization |
| Streaming stalls or loses events | Bounded queue, no I/O in hook, required JetStream ack, fail-closed abort, sequence chain receipt | Disable streaming only in a new protocol; never silently drop under v4 |
| OFS event contract not accepted by OFS | Typed event contract review; do not bypass outbox validation | Keep bundle import as the only attested path |
| OFS runtime rejects M3/M4 | Extend attestation with fixtures/tamper tests; keep V1/M2 behavior byte-identical | Revert ofs-runtime commit; M4 bundle remains valid for InvariantComputer |
| Overclaiming from per-position aggregates | E1 ceiling text in protocol/report/UI; descriptive-only diagnostics | Remove read model/panel; capture package stays |
| Reusing a consumed one-shot | v4 uses fresh run ID/flag; v1/v2/v3 remain sealed in predecessor bindings | No rerun under any old protocol |

## Validation path when implemented

```sh
uv run pytest tests/test_inkling2_module_tap_runtime_v4.py tests/test_inkling2_module_tap_capture_v4.py tests/test_inkling2_ofs_event_stream.py -q
uv run ng-run-inkling2-module-tap-capture-v4 --validate-protocol
uv run ng-run-inkling2-module-tap-capture-v4 --repo-root . --model-dir /nonexistent --protocol /nonexistent --output-dir /nonexistent-out
cd ../ofs-runtime/runtime && uv run pytest tests/test_scientific_bundle_attestation.py -q
```

Routine validation must never import `mlx`/`omlx` or load the checkpoint. No
`--authorize-*` invocation occurs during implementation.

## Implementation record (2026-12-28)

Software implemented (payload-free, fake runtime only; the one-shot has NOT
been executed or authorized):

- **Protocol:** `protocols/measurement_contracts/neural_geometry_inkling2_module_tap_capture_protocol_v4.json`
  - canonical SHA-256
    `5ce8f4c172e9df6fa1c81b06f35a585cfbf93fcf9ac526e1b5afaf71c2d9007c`
  - file SHA-256
    `60875732af092abaec190d4040865149593ed64e0fb4a4d3fdab9e5f3fd9ce74`
  - reserved run ID `pythia410m-inkling2-mini-module-tap-capture-20261228-v4`; flag
    `--authorize-inkling2-module-tap-capture-one-shot-v4`; all authorization
    flags false; supersedes the consumed v3 protocol.
- **Runtime:** `src/neural_geometry/inkling2_module_tap_runtime_v4.py`
  (`InklingModuleTapSessionV4`, schema `sno.inkling2_module_tap_runtime.v4`);
  computes the 11 position strata per visit in-hook, retains only small probe
  slices, and restores all patched oMLX objects.
- **Capture:** `src/neural_geometry/inkling2_module_tap_capture_v4.py`
  (`ng-run-inkling2-module-tap-capture-v4`) with `_PositionStratumGroupAccumulator`,
  `compute_v4_vectors`, authorization-first CLI, exact four-file package
  validation/ingestion, attempt/failure receipts, and 433-tap-visit determinism
  check. Validation on the fake runtime returns `valid: true`,
  `position_stratum_observation_count: 1056`,
  `attention_row_probe_observation_count: 288`,
  `attention_row_probe_measured_head_observation_count: 6912` (for the
  equivalence-passing fake), and `ofs_stream_acked_count: 768`.
- **OFS stream:** `src/neural_geometry/inkling2_ofs_event_stream.py`
  (`OfsJetStreamTapPublisher`), bounded queue (`maxsize = 64`),
  `5.0 s` backpressure timeout → `ABORT_CAPTURE_FAIL_CLOSED`, background
  publisher, `Nats-Msg-Id = eventId`, `768` events, event-chain SHA-256
  receipt. Events are built per prompt after the prompt's forward and
  published asynchronously while subsequent prompts run.
- **OFS attestation (sibling repo):**
  `ofs-runtime/runtime/src/ofs_runtime/scientific_bundle_attestation.py` now
  validates M3/M4 profiles, the neuronHeadCapture section, and the new receipt
  types; `ofs-runtime/runtime/tests/test_scientific_bundle_attestation.py`
  gained M3/M4 fixture and tamper tests (64 passed; the one pre-existing
  environment failure `test_adapter_package_requirement_and_core_identity_are_not_poisoned`
  remains).
- **Validation executed:**
  - `uv run pytest tests/test_inkling2_module_tap_runtime_v4.py -q` → `7 passed`
  - `uv run pytest tests/test_inkling2_ofs_event_stream.py -q` → `7 passed`
  - `uv run pytest tests/test_inkling2_module_tap_capture_v4.py -q` → `12 passed`
    (about 3 minutes on the fake 16-prompt, 1,381–1,383-token runtime)
  - `uv run ng-run-inkling2-module-tap-capture-v4 --validate-protocol` →
    `valid: true`, `execution_authorized: false`, `authorization_consumed: false`
  - refusal without flag → exit `1`, no path or model access
  - `uv run pytest tests/test_project_governance.py tests/test_validate_stage.py -q` → `11 passed`
  - `uv run python scripts/validate_stage.py docs` → exit `0`
- **Not done / next:** owner decision on the primary question Q1 gate
  configuration, any real M1 Max preflight, and any authorized one-shot
  execution. The M4 scientific bundle is unchanged; the InvariantOS Neural
  Atlas prototype gained a specimen picker (`worldset-os` `f3a0ab0`) that lists
  the Model Atlas v3/v4 spines and the neuron/head capture v3 view, and a future
  v4 package would need its own bundle/atlas version.
