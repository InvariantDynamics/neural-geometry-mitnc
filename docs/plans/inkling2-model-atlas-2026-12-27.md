# Inkling-2-Mini Model Atlas and guarded full-model capture

Date: 2026-12-27
Status: `CAPTURE_V1_FAILED_NO_RETRY_CAPTURE_V2_PASSED_V2_ATLAS_BUILT_MODULE_TAPS_PASSED_MODULE_TAP_ROUTING_V2_PASSED`
Product contract: `protocols/product_contracts/neural_atlas_inkling2_model_atlas_v1.json`
Product contract v2: `protocols/product_contracts/neural_atlas_inkling2_model_atlas_v2.json`
Capture protocol v1 (consumed, failed): `protocols/measurement_contracts/neural_geometry_inkling2_model_atlas_capture_protocol_v1.json`
Capture protocol v2 (consumed, succeeded): `protocols/measurement_contracts/neural_geometry_inkling2_model_atlas_capture_protocol_v2.json`

## Goal

Begin expanding Neural Geometry and Neural Tomography into a per-model Neural
Atlas for the models we actually observe, starting with
`Inkling-2-Mini-oQ4e-mtp`:

1. catalog the entire `Inkling-2-Mini-oQ4e-mtp` structure (all 24 text layers,
   48 layer visits plus the final-norm readout at index 48, module families,
   MoE, loop core, vision tower, DSpark MTP, quantization, storage) as a
   deterministic metadata-only catalog;
2. connect that catalog to the Neural Atlas as a dedicated, read-only
   **Inkling Model Atlas** surface that binds the preserved v2 aggregate-only
   experiment package and maps every visit and layer with explicit
   `MEASURED_AGGREGATE_PRESENT` versus `NOT_MEASURED` evidence states; and
3. add a separately authorized, fail-closed full-model capture protocol and
   runner that can capture all 49 visit states as aggregate formal-v1 vectors
   when (and only when) an explicit one-shot authorization is given.

## Boundary

The work is confined to these new artifacts:

- `src/neural_geometry/inkling2_model_catalog.py` — deterministic architecture
  and module catalog derived from the frozen `config.json` and
  `model.safetensors.index.json` metadata already bound by
  `src/neural_geometry/inkling2_observer.py`.
- `protocols/product_contracts/neural_atlas_inkling2_model_atlas_v1.json` —
  frozen Inkling Model Atlas read-model contract.
- `src/neural_geometry/neural_atlas_inkling2_model_atlas.py` — metadata-only
  read-model builder/validator, static HTML renderer, exact four-file
  outside-Git package writer/loader, and CLIs.
- `protocols/measurement_contracts/neural_geometry_inkling2_model_atlas_capture_protocol_v1.json`
  — frozen payload-free full-model capture protocol with all authorization flags
  false (one-shot consumed and failed; no retry).
- `protocols/measurement_contracts/neural_geometry_inkling2_model_atlas_capture_protocol_v2.json`
  — successor capture protocol adding explicit per-group/per-visit abstention
  for degenerate visit states; its one-shot was executed once and succeeded
  (no retry).
- `protocols/measurement_contracts/neural_geometry_inkling2_module_tap_capture_protocol_v1.json`
  — module-tap protocol (visit_entry/post_attention/post_mlp); its one-shot was
  executed once and succeeded (no retry).
- `src/neural_geometry/inkling2_model_atlas_capture_v2.py` — successor
  abstention-aware guarded capture runner and package validator.
- `src/neural_geometry/inkling2_model_atlas_capture.py` — guarded capture runner,
  exact aggregate-only package validator, and authorization-first CLI.

No existing Inkling v1/v2 protocol, package, review, or Neural Atlas seven-route
bundle is modified. The frozen seven-route bundle and its snapshot digests stay
intact.

## Catalog: what the entire model contains

Derived from the frozen checkpoint metadata (`config.json` SHA-256
`748bb4b8…`, `model.safetensors.index.json` SHA-256 `b4004624…`):

- **Text spine:** `Inkling2LoopForConditionalGeneration`, `inkling2_loop_text`,
  `hidden_size = 2304`, `24` layers, `vocab_size = 201024`
  (`unpadded = 200058`, `eos = 200006`), `intermediate_size = 1152`.
- **Loop:** prelude layers `0..5`, loop core `6..17` repeated `3` times
  (visits `6..17`, `18..29`, `30..41`), coda layers `18..23` (visits
  `42..47`), final readout at visit `48`; `is_varloop = false`,
  `gate_rank = 64`. Visits `6`, `18`, and `30` capture the identical prelude
  state.
- **Attention:** `24` heads, `8` KV heads, `head_dim = 128`; `20`
  sliding-window layers (`sliding_window_size = 1024`, `rel_extent = 1024`,
  `d_rel = 16`) and `4` full-attention layers (`5`, `11`, `17`, `23`).
- **MoE:** `128` routed experts, top-`8`, `0` shared experts, route scale
  `8.0`.
- **Quantization:** oQ4e mixed precision — 8-bit affine (group 64) for
  embedding, LM head, and all attention projections; 4-bit nvfp4 (group 16)
  routed experts on layers `0..19`; 4-bit affine (group 64) routed experts on
  layers `20..23`.
- **Other components:** `23`-layer vision tower (outside the text visit
  schedule) and the `3`-layer DSpark MTP draft with an RNN-hidden Markov head
  in `mtp.safetensors` (54 tensors).
- **Storage:** `1,098` main-model tensors + `54` DSpark tensors =
  `1,152` tensors, `16,847,362,336` stored bytes; `15` checkpoint files,
  `16,873,811,514` bytes. The catalog records exact per-family and per-layer
  tensor counts and stored bytes; no weights are loaded.

## Inkling Model Atlas read model

`sno.neural_atlas_inkling2_model_atlas.v1` is a metadata-only, `VIEW_ONLY`
read model. It contains:

- **Model identity and connection**: model, base model, architecture,
  quantization, checkpoint binding, loader, forward signature, host
  (`local-m1max-host`, `<local-lan-ip>`), observer frame, and explicit
  `live_session_opened = false`, `model_load_performed = false`,
  `model_weights_loaded = false`, and
  `capture_interface_state = FAIL_CLOSED_AWAITING_ONE_SHOT_AUTHORIZATION`.
- **Architecture catalog**: text architecture, loop, attention, MoE, vision,
  MTP/DSpark, quantization, storage summary, 14 module families, 5 global
  components, 24 layer rows, and 49 visit-state rows (`0..48`).
- **Full visit map**: all 49 visit states with layer, loop pass, block,
  attention kind, capture semantics, identical-prelude markers, and evidence
  state. Exactly 11 visit states have stored aggregate evidence in the v2
  package (`8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48`); the other 38 are
  explicitly `NOT_MEASURED` and are never imputed.
- **Experiment findings** copied from the preserved v2 aggregate-only package
  without recomputation: the nominal G4-style gate
  (visit 24 → visit 48, `macro_error = 0.392484`, `4/6` groups within `0.50`,
  target-permutation `p = 0.000999`, coupled family-block permutation
  `p = 0.001998`, structured subgroup `0.524003` above tolerance), the nine
  G5-style localization cells (all `candidate_fixed_map_neighbor`, with the
  observer-ablation cell atlas-ineligible by frozen design), and the 26-group
  stored formal-v1 vectors at each of the 11 captured visit states.
- **Boundaries and ledger**: `NO_RETRY` for consumed v1/v2, sealed `letters`
  replication groups, `38/49` unmeasured visit states, capture not authorized,
  atlas admission not established, fresh-prompt generalization not established,
  product readiness not established.
- **Provenance**: exact source bindings for every layer, visit, G4 result,
  G5 cell, aggregate package, and contract, with SHA-256 digests and JSON
  pointers.

The reader accepts the six-file v2 aggregate package from outside Git, checks
the manifest, file digests, schema and identity bindings, and computes no
research metric. It writes an exact four-file outside-Git package:
`inkling2_model_atlas_read_model.json`, `index.html`, `validation.json`,
`manifest.json` (written last).

## Guarded full-model capture

The capture path is declared and fail-closed:

- Protocol: `neural_geometry_inkling2_model_atlas_capture_protocol_v1`,
  canonical SHA-256 `213afc5d…`, reserved run ID
  `pythia410m-inkling2-mini-model-atlas-capture-20261227-v1`.
- Every authorization flag is false. The only gate is the explicit CLI flag
  `--authorize-inkling2-model-atlas-capture-one-shot`, checked before path
  resolution, protocol read, model-directory access, model load, or output
  creation.
- Under authorization it would capture visits `0..48` for the 26 opened G4 v0.4
  prompt groups, run a repeated-forward determinism check, persist only
  aggregate formal-v1 vectors (no prompt text, hidden states, logits, or
  weights), write an exact four-file aggregate-only package atomically with
  attempt/failure receipts, and establish no scientific claim.
- The protocol binds the consumed v1/v2 one-shots as predecessors and does not
  reopen them, the 26 opened groups, and the four sealed `letters` replication
  groups.

The live v1 capture was later attempted once and failed; the v2 successor
capture and the module-tap capture each ran once under separate explicit owner
authorizations. All live capture protocols are now consumed and no retry is
permitted. Routine validation exercises only a fake runtime.

## Non-goals

- No new model inference, model load, or live oMLX session in this increment.
- No reopening of the consumed v1 or v2 one-shots, no refit, no retry.
- No opening of the four sealed `letters` replication groups.
- No change to the frozen seven-route Neural Atlas bundle, its product-proof
  digests, or its hosted-review chain.
- No claim of cross-model transfer, fresh-prompt generalization, replication,
  scaling, allometry, mechanism, resonance, measured operational savings,
  atlas admission, steering safety, or product readiness.

## Assumptions

- The catalog values are derived from the frozen checkpoint metadata on the M1
  Max; the config and weight-index digests are already pinned in
  `inkling2_observer.py`.
- The preserved v2 package
  (`inkling2-experiment-041b3531-31e3-49d5-b4bc-2ce80da84916`) is the
  authoritative aggregate-only Inkling evidence artifact; exact deterministic
  replay is host-numeric sensitive, so the read model verifies package identity
  and digests rather than recomputing G4/G5 analysis.
- The read model and capture interface are metadata-only and never import
  `mlx` or `omlx` at module import time.

## Evidence class

`PAYLOAD_FREE_NEURAL_ATLAS_INKLING2_MODEL_ATLAS_SOFTWARE_AND_CONTRACT` for the
catalog, read model, package, and guarded capture software. The Inkling-2-Mini
v2 result remains an exact finite-roster E2 finding at the evidence ceiling
already recorded in
[`../reviews/inkling2-mini-g4-g5-v2-result-review-2026-12-26.md`](../reviews/inkling2-mini-g4-g5-v2-result-review-2026-12-26.md).
This increment adds no new measurement evidence.

## Validation path

```sh
uv run pytest tests/test_inkling2_model_catalog.py tests/test_neural_atlas_inkling2_model_atlas.py tests/test_inkling2_model_atlas_capture.py tests/test_inkling2_observer.py tests/test_inkling2_experiment_contract.py tests/test_inkling2_experiment_runner.py -q
uv run ng-validate-inkling2-model-catalog
uv run ng-build-neural-atlas-inkling2-model-atlas --repo-root . --inkling2-package-dir /outside-git/inkling2-v2/package --output-dir /outside-git/inkling2-model-atlas
uv run ng-validate-neural-atlas-inkling2-model-atlas --repo-root . --package-dir /outside-git/inkling2-model-atlas --inkling2-package-dir /outside-git/inkling2-v2/package
uv run ng-run-inkling2-model-atlas-capture --validate-protocol
uv run pytest tests/test_project_governance.py tests/test_validate_stage.py -q
uv run ng-validate-project-governance --repo-root .
uv run python scripts/validate_stage.py docs
```

The exact registered package entry points are listed in
[`../validation.md`](../validation.md). The build and validate commands above
are illustrative outside-Git paths; the shipped package is written only to an
absent or empty directory outside Git.

## v2 software increment: 49-visit capture ingestion and loop dynamics

Added after the v1 surface was merged in PR #42:

- Contract: `protocols/product_contracts/neural_atlas_inkling2_model_atlas_v2.json`
  (canonical SHA-256 `dfe92cc3ce8f6f359914afaec4cea52b6b98c981c41c1b5c22ec722f86fdc012`),
  freezing `sno.neural_atlas_inkling2_model_atlas.v2`.
- Module: `src/neural_geometry/neural_atlas_inkling2_model_atlas_v2.py`
  (`tests/test_neural_atlas_inkling2_model_atlas_v2.py`).
- `load_inkling2_capture_package` validates and ingests an exact four-file
  aggregate-only full-model capture package produced by the capture v2 runner
  (all 49 visit states, 26 opened groups).
- The v2 read model maps all 49 visit states and all 24 layers, carries explicit
  per-visit and per-group evidence states (`MEASURED_AGGREGATE_PRESENT`,
  `ABSTAINED_IDENTICAL_UNIT_STATES`, `ABSTAINED_CONSTANT_DISTANCE_RANKS`,
  `NOT_MEASURED`), never imputes an abstained or unmeasured value, compares
  the 11 visits shared with the preserved v2 experiment package
  (`overlap_vector_max_absolute_difference`), keeps the v2 G4/G5 evidence
  verbatim, and emits 87 source bindings.
- Declared `sno.inkling2_loop_dynamics_diagnostic.v1`: for each loop-core layer
  `6..17`, pass transitions `0→1`, `1→2`, `0→2` report per-group RMS vector
  differences over the usable measured groups, mean/max RMS, per-metric
  mean/max absolute deltas, zero-delta flags, and explicit abstention status
  when no group pair is measurable; the visits `6/18/30` identical-prelude
  invariance check is reported separately. It is descriptive only
  (`diagnostic_only: true`, `claim_upgrade: false`, `gate_effect: "none"`) and
  is not a convergence theorem, fixed-point claim, or mechanism claim.
- The renderer displays precomputed values only (`loop_dynamics_recomputation`
  is a forbidden renderer permission), adds **Full-model capture** and **Loop
  dynamics** sections with table equivalents, and preserves the offline
  `VIEW_ONLY` / no-execution boundary.
- CLIs: `ng-build-neural-atlas-inkling2-model-atlas-v2` and
  `ng-validate-neural-atlas-inkling2-model-atlas-v2`.
- The v2 surface was first validated with a synthetic fake-runtime capture
  package; the owner-authorized v2 one-shot then produced a real capture
  package and the real v2 Atlas was built and validated (see below).
- Deeper per-module probing is specified in
  [`inkling2-module-tap-contract-2026-12-27.md`](inkling2-module-tap-contract-2026-12-27.md)
  and implemented in `inkling2_module_tap_runtime.py`,
  `inkling2_module_tap_capture.py`, and `inkling2_module_tap_diagnostics.py`
  (post-attention/post-MLP taps; the in-memory overlay modifies no oMLX file).
  Its one-shot was executed once and succeeded; see below.

## Live capture v1 one-shot outcome (2026-12-27)

The owner-authorized one-shot
`pythia410m-inkling2-mini-model-atlas-capture-20261227-v1` ran once on the M1
Max and **failed** after six of 26 groups. The authorization is consumed and
retry under the v1 capture protocol is forbidden. The preserved failure is
documented in
[`../reviews/inkling2-model-atlas-capture-failure-review-2026-12-27.md`](../reviews/inkling2-model-atlas-capture-failure-review-2026-12-27.md).

- Failure: `ValueError: metric fidelity is undefined for constant distance
  ranks` at group 7 (`compass_octants_shuffled_labels_v0`), before any package
  was published.
- Cause: visit 0 captures the normalized final-token embedding; every structure
  unit shares the same final-token templates, so all unit states are identical
  at visit 0. The 8-unit group produces exactly tied pairwise cosine distances
  and the Spearman term raises. The 12-unit groups had produced a spurious
  degenerate visit-0 vector from floating-point noise.
- Successor software (implemented; later authorized and executed, see below):
  - Protocol: `protocols/measurement_contracts/neural_geometry_inkling2_model_atlas_capture_protocol_v2.json`
    (canonical SHA-256 `608d3ab8de90aac89ecd6406056c069f47d6ad879dcebffd43233904b04345f3`),
    reserved run ID `pythia410m-inkling2-mini-model-atlas-capture-20261227-v2`,
    authorization flag `--authorize-inkling2-model-atlas-capture-one-shot-v2`,
    all authorization flags false.
  - Module: `src/neural_geometry/inkling2_model_atlas_capture_v2.py`
    (`tests/test_inkling2_model_atlas_capture_v2.py`), CLI
    `ng-run-inkling2-model-atlas-capture-v2`.
  - It detects identical unit states after mean aggregation and constant or
    non-positive observed cosine distances, recording
    `ABSTAIN_IDENTICAL_UNIT_STATES` or `ABSTAIN_CONSTANT_DISTANCE_RANKS` with
    no vector and no scale fit instead of a spurious vector or an abort.
  - The v2 Atlas read model was updated to ingest these explicit abstentions.
  - The v2 one-shot required a fresh separate explicit owner authorization and
    was later authorized and run successfully; see the outcome section below.

## Live capture v2 one-shot outcome (2026-12-27)

After separate explicit owner one-shot authorization, the successor capture ran
once on the M1 Max and **succeeded**:

- Run ID: `pythia410m-inkling2-mini-model-atlas-capture-20261227-v2`
- Package ID: `inkling2-model-atlas-capture-e8696a3d-bd6a-4b30-bed4-8b079ad5c998`
- Protocol: `neural_geometry_inkling2_model_atlas_capture_protocol_v2`
  (canonical `608d3ab8…`)
- 26 groups × 49 visit states = 1,274 group-visit cells: `1,250`
  `MEASURED_VECTOR` and `24` `ABSTAIN_IDENTICAL_UNIT_STATES` (visit 0 for 24
  groups; visit 0 still has 2 measured groups from the answer-bearing
  `months_offset_addition_multitemplate_answered*` groups; visits 1..48 have
  26 measured groups each).
- Repeated-forward determinism: `0.0` across all 49 visit states.
- Timings: model load `4.010 s`; generation `115.638 s`; 741 prompts;
  12,771 active tokens.
- The authorization is consumed and retry under the v2 capture protocol is
  forbidden. The preserved review is
  [`../reviews/inkling2-model-atlas-capture-v2-result-review-2026-12-27.md`](../reviews/inkling2-model-atlas-capture-v2-result-review-2026-12-27.md).

The v2 Inkling Model Atlas was then built outside Git from the real capture
package plus the preserved v2 experiment package:

- Output: `~/Research/neural-geometry-lab/reports/2026-12-27-inkling2-model-atlas-v2`
- Validation: `valid: true`, 24 layers, 49 visit states, 49 captured, 0 not
  measured, 9 G5 cells, 12 loop-core layers, `identical_prelude_identical: true`,
  `authority_state: VIEW_ONLY`, `scientific_claim_ready: false`.
- Overlap with the 11 visits of the preserved v2 experiment package:
  `overlap_vector_max_absolute_difference = 0.0`.
- Loop dynamics: layer 6 transitions are zero-delta (visits 6/18/30 identical
  prelude state); layers 7..17 show nonzero pass-to-pass RMS differences.
- Files: `inkling2_model_atlas_read_model.json` (812,248 bytes,
  `f9e62fd2…`), `index.html` (992,818 bytes, `1369f3ae…`), `validation.json`
  (1,022 bytes, `216a5cb3…`), `manifest.json` (840 bytes, `cd28e7ba…`).

## Module-tap capture one-shot outcome (2026-12-28 UTC)

After separate explicit owner one-shot authorization, the module-tap capture ran
once on the M1 Max and **succeeded**:

- Run ID: `pythia410m-inkling2-mini-module-tap-capture-20261227-v1`
- Package ID: `inkling2-module-tap-capture-2a7d4f41-a562-4dfd-9c05-f28b7a0745a4`
- Protocol: `neural_geometry_inkling2_module_tap_capture_protocol_v1`
  (canonical `1e466733503acb4db7656e1901cbea90aba3f68f92f5a0df0b5454132b803b77`)
- 26 groups × 145 tap-visits (49 `visit_entry` + 48 `post_attention` + 48
  `post_mlp`): `3,746` `MEASURED_VECTOR`, `24`
  `ABSTAIN_IDENTICAL_UNIT_STATES` (visit 0 `visit_entry` for 24 groups), `52`
  `NOT_APPLICABLE_FINAL_READOUT`; determinism `0.0`; no raw payloads
  persisted.
- Diagnostics on M5 Max: `post_mlp(v) == visit_entry(v+1)` identical over the
  45 continuing visits (`0.0`); identical-prelude check `visit_entry` `0.0`
  while `post_attention` (`0.850160`) and `post_mlp` (`0.494887`) differ
  because loop passes enter layer 6 with different loop messages/blocks;
  39 full-coverage sliding-window visits show attention transition mean
  `0.048338` vs MLP `0.045022`, while 8 full-attention visits show `0.023920`
  vs `0.035882` (descriptive only; sliding window is inactive for the 6–51
  token roster). Full detail in
  [`../reviews/inkling2-module-tap-capture-result-review-2026-12-27.md`](../reviews/inkling2-module-tap-capture-result-review-2026-12-27.md)
  and
  [`inkling2-module-taps-and-neuron-basis-research-2026-12-27.md`](inkling2-module-taps-and-neuron-basis-research-2026-12-27.md).
- Authorization is consumed; retry under the module-tap v1 protocol is
  forbidden. The diagnostics are descriptive only (`claim_upgrade: false`,
  `gate_effect: "none"`).

## Module-tap/routing capture v2 one-shot outcome (2026-12-28 UTC)

After separate explicit owner one-shot authorization, the expanded capture ran
once on the M1 Max and **succeeded**:

- Run ID: `pythia410m-inkling2-mini-module-tap-capture-20261227-v2`
- Package ID: `inkling2-module-tap-capture-fee7a937-72f8-4c4e-991d-c7af4b81a530`
- Protocol: `neural_geometry_inkling2_module_tap_capture_protocol_v2`
  (canonical `99116cfb…`, file `922f96c7…`)
- Prompt family: 2 groups × 8 prompts (`16` prompts), `1,381–1,383` Inkling
  tokens each, all above the `1024`-token sliding window; `22,112` active
  tokens; `768` routing observations.
- State taps: `285` `MEASURED_VECTOR`, `5` `ABSTAIN_IDENTICAL_UNIT_STATES`
  (positive group: `visit_entry` visits 0 and 1, `post_attention` visit 0,
  `post_mlp` visit 0; shuffled control: `visit_entry` visit 0), `4`
  `NOT_APPLICABLE_FINAL_READOUT`.
- Determinism: `max_absolute_difference = 0.0`, `routing_identical = true`.
- oMLX was unloaded before the capture and reloaded afterward (`loaded_count:
  1`).
- Diagnostics v2 on the M5 Max: cross-tap identity `0.0` over 45 continuing
  visits; attention-kind full-coverage summary:
  - sliding window (38 full visits): attention transition mean `0.053157`,
    MLP transition mean `0.076543`;
  - full attention (8 visits): attention transition mean `0.108341`, MLP
    transition mean `0.049618`.
- MoE routing: `6,144` top-8 selections over `768` prompt-visits; `119` of
  `128` experts selected at least once; `8–15` unique experts per visit;
  `max_expert_selection_share = 1.0` at every visit; entropy `1.751–2.075`.
- Authorization is consumed; retry under the v2 module-tap protocol is
  forbidden. Full detail in
  [`../reviews/inkling2-module-tap-routing-capture-v2-result-review-2026-12-27.md`](../reviews/inkling2-module-tap-routing-capture-v2-result-review-2026-12-27.md).

## Validation executed (2026-12-27)

- `uv run pytest tests/test_inkling2_model_catalog.py tests/test_neural_atlas_inkling2_model_atlas.py tests/test_inkling2_model_atlas_capture.py -q` → `24 passed` (v1 increment).
- `uv run pytest tests/test_inkling2_model_atlas_capture_v2.py tests/test_neural_atlas_inkling2_model_atlas_v2.py tests/test_neural_atlas_inkling2_model_atlas.py tests/test_inkling2_model_atlas_capture.py tests/test_inkling2_model_catalog.py tests/test_project_governance.py tests/test_validate_stage.py -q` → `62 passed`.
- `uv run pytest tests/test_inkling2_model_atlas_capture_v2.py tests/test_neural_atlas_inkling2_model_atlas_v2.py tests/test_project_governance.py tests/test_validate_stage.py -q` → `38 passed`.
- `uv run pytest -q` → `1716 passed`.
- `uv run ng-validate-project-governance --repo-root .` → `valid: true`, `299` registered package entry points, `0` undocumented commands.
- `uv run python scripts/validate_stage.py inkling2-model-atlas-v2` → exit `0`.
- `uv run python scripts/validate_stage.py inkling2-model-atlas-capture-v2` → exit `0`.
- `uv run python scripts/validate_stage.py no-model` → exit `0` (full offline CI-equivalent stage, including the new catalog and capture-protocol steps).
- `uv run ng-validate-inkling2-model-catalog` → `valid: true`, canonical `b622d5df…`, 24 layers, 49 visit states, 1,152 tensors, 16,847,362,336 stored bytes.
- `uv run ng-run-inkling2-model-atlas-capture --validate-protocol` → `valid: true`, `execution_authorized: false`, `authorization_consumed: false`, `reserved_run_id: pythia410m-inkling2-mini-model-atlas-capture-20261227-v1`; its one-shot was then consumed by the failed live attempt above.
- `uv run ng-run-inkling2-model-atlas-capture` without the authorization flag → refusal JSON and exit `1` before any path, protocol, model, or output access.
- `uv run ng-run-inkling2-model-atlas-capture-v2 --validate-protocol` → `valid: true`, `execution_authorized: false`, `authorization_consumed: false`, `reserved_run_id: pythia410m-inkling2-mini-model-atlas-capture-20261227-v2`; its one-shot has not been used.
- `uv run ng-run-inkling2-model-atlas-capture-v2` without the authorization flag → refusal JSON and exit `1` before any path, protocol, model, or output access.
- `uv run ng-run-inkling2-model-atlas-capture-v2 ... --authorize-inkling2-model-atlas-capture-one-shot-v2` → executed once on the M1 Max; published valid package `inkling2-model-atlas-capture-e8696a3d-bd6a-4b30-bed4-8b079ad5c998` with 26 groups, 49 visit states, 1,250 measured vectors, 24 visit-0 abstentions, and determinism `0.0`; authorization consumed and no retry.
- `uv run ng-run-inkling2-model-atlas-capture-v2 --repo-root . --validate-package ~/Research/neural-geometry-lab/reports/2026-12-27-inkling2-model-atlas-capture-v2/package` (on M5 Max) → `valid: true`, `measured_vector_count: 1250`, `abstained_vector_count: 24`.
- `uv run pytest tests/test_inkling2_module_tap_runtime.py tests/test_inkling2_module_tap_capture.py tests/test_inkling2_module_tap_diagnostics.py -q` → `24 passed` (module-tap increment, fake layer class only; no MLX or model load).
- `uv run pytest tests/test_inkling2_module_tap_runtime.py tests/test_inkling2_module_tap_capture.py tests/test_inkling2_module_tap_diagnostics.py tests/test_project_governance.py tests/test_validate_stage.py -q` → `35 passed`.
- `uv run pytest -q` → `1740 passed`.
- `uv run ng-run-inkling2-module-tap-capture --validate-protocol` → `valid: true`, `execution_authorized: false`, `authorization_consumed: false`, `tap_ids: [visit_entry, post_attention, post_mlp]`, `tap_visit_count_per_group: 145`, reserved run ID `pythia410m-inkling2-mini-module-tap-capture-20261227-v1`.
- `uv run ng-run-inkling2-module-tap-capture --repo-root . --protocol /nonexistent --model-dir /nonexistent` without the flag → refusal JSON and exit `1` before any path, protocol, model, or output access.
- `uv run ng-validate-project-governance --repo-root .` → `valid: true`, `301` registered package entry points, `0` undocumented commands.
- `uv run python scripts/validate_stage.py inkling2-module-taps` → exit `0`.
- `uv run ng-run-inkling2-module-tap-capture ... --authorize-inkling2-module-tap-capture-one-shot` → executed once on the M1 Max; published valid package `inkling2-module-tap-capture-2a7d4f41-a562-4dfd-9c05-f28b7a0745a4` with 26 groups, 145 tap-visits/group, 3,746 measured vectors, 24 abstentions, 52 not applicable, determinism `0.0`; authorization consumed and no retry.
- `uv run ng-run-inkling2-module-tap-capture --repo-root . --validate-package ~/Research/neural-geometry-lab/reports/2026-12-27-inkling2-module-tap-capture/package` → `valid: true`, `measured_vector_count: 3746`, `abstained_vector_count: 24`, `not_applicable_count: 52`.
- `uv run ng-diagnose-inkling2-module-taps --repo-root . --package-dir ~/Research/neural-geometry-lab/reports/2026-12-27-inkling2-module-tap-capture/package --output ~/Research/neural-geometry-lab/reports/2026-12-27-inkling2-module-tap-capture/inkling2_module_tap_diagnostics.json` → exit `0`; diagnostics SHA-256 `950daefe746ca6e572e278c1c1ac0b15b15cdcdf3a426edcfadd58b9744c1068`.
- `uv run ng-build-neural-atlas-inkling2-model-atlas-v2 ...` (real capture + preserved v2 experiment package) → valid v2 package at `~/Research/neural-geometry-lab/reports/2026-12-27-inkling2-model-atlas-v2`; `ng-validate-neural-atlas-inkling2-model-atlas-v2` → `valid: true`, 24 layers, 49 visits, 49 captured, 0 not measured, 9 G5 cells, `identical_prelude_identical: true`.
- `uv run pytest tests/test_inkling2_long_context_prompt_family.py tests/test_inkling2_module_tap_runtime_v2.py tests/test_inkling2_module_tap_capture_v2.py tests/test_inkling2_module_tap_diagnostics_v2.py tests/test_neural_atlas_inkling2_model_atlas_v3.py tests/test_neural_atlas_folio_export.py tests/test_project_governance.py tests/test_validate_stage.py -q` → `81 passed`.
- `uv run pytest -q` → `1810 passed`.
- `uv run ng-validate-project-governance --repo-root .` → `valid: true`, `307` registered package entry points, `0` undocumented commands.
- `uv run ng-validate-inkling2-long-context-prompt-family --repo-root .` → `valid: true`, 2 prompt sets, 16 prompts, 1,381–1,383 Inkling tokens, all prompts exceed sliding window 1024.
- `uv run ng-run-inkling2-module-tap-capture-v2 --validate-protocol` → `valid: true`, `execution_authorized: false`, `authorization_consumed: false`, `tap_ids: [visit_entry, post_attention, post_mlp, moe_routing]`, `tap_visit_count_per_group: 193`, reserved run ID `pythia410m-inkling2-mini-module-tap-capture-20261227-v2`.
- `uv run ng-build-neural-atlas-inkling2-model-atlas-v3 ...` → built valid v3 package at `~/Research/neural-geometry-lab/reports/2026-12-27-inkling2-model-atlas-v3`; `ng-validate-neural-atlas-inkling2-model-atlas-v3` → `valid: true`, 24 layers, 49 visits, 0 not measured, module taps 3,746 measured / 24 abstained, sub-block visits 48, loop-pass layers 12, cross-tap identity true.
- `uv run ng-export-neural-atlas-folio-input --read-model <v3 read model> --output <v3 dir>/inkling2_folio_cartography_input.json --seed 42` → `valid: true`, 49 visit folios (48 measured, 1 abstained), 26 anchors, canonical `35da2b8f…`.

## Built outside-Git package (2026-12-27)

Command:

```sh
uv run ng-build-neural-atlas-inkling2-model-atlas \
  --repo-root . \
  --inkling2-package-dir ~/Research/neural-geometry-lab/reports/2026-12-26-inkling2-mini-g4-g5-v2/package \
  --output-dir ~/Research/neural-geometry-lab/reports/2026-12-27-inkling2-model-atlas \
  --created-at 2026-12-27T00:00:00Z
```

Validation:

```sh
uv run ng-validate-neural-atlas-inkling2-model-atlas \
  --repo-root . \
  --package-dir ~/Research/neural-geometry-lab/reports/2026-12-27-inkling2-model-atlas \
  --inkling2-package-dir ~/Research/neural-geometry-lab/reports/2026-12-26-inkling2-mini-g4-g5-v2/package
```

Result: `valid: true`, `layer_count: 24`, `visit_state_count: 49`,
`captured_visit_count: 11`, `not_measured_visit_count: 38`, `g5_cell_count: 9`,
`authority_state: VIEW_ONLY`, `scientific_claim_ready: false`.

Package files (outside Git):

| File | SHA-256 |
| --- | --- |
| `index.html` (345,366 bytes) | `f7cf431aee063655f34c19c30056e50aa50f99ebb431247b8b97cac5d7ed79d6` |
| `inkling2_model_atlas_read_model.json` (274,827 bytes) | `412e7e045c8523c49a11060883681585851c4ea2f2e340d0268f1302c843dc8e` |
| `validation.json` (949 bytes) | `3d66b87366078bbfee042ef16c7f5dcce37553e6831d4edad8da8a34bef27232` |
| `manifest.json` (840 bytes) | `660138d8908bc4b6cca369e865f6d446e1e6f03479ecbcb2b7b97b05898836e6` |

The read model contains 85 source bindings, 8 blockers, and 6 failure-ledger entries.
This package is a metadata-only product artifact; it does not admit the Inkling
result into the Atlas as a scientific claim and does not open a live model
session.

### v3 Inkling Model Atlas (module taps and diagnostics, 2026-12-28 UTC)

Built outside Git from the three real aggregate-only inputs (preserved v2
experiment package, full-model capture v2 package, module-tap capture v1
package):

```sh
uv run ng-build-neural-atlas-inkling2-model-atlas-v3 \
  --repo-root . \
  --inkling2-package-dir ~/Research/neural-geometry-lab/reports/2026-12-26-inkling2-mini-g4-g5-v2/package \
  --capture-package-dir ~/Research/neural-geometry-lab/reports/2026-12-27-inkling2-model-atlas-capture-v2/package \
  --module-tap-package-dir ~/Research/neural-geometry-lab/reports/2026-12-27-inkling2-module-tap-capture/package \
  --output-dir ~/Research/neural-geometry-lab/reports/2026-12-27-inkling2-model-atlas-v3 \
  --created-at 2026-12-28T01:42:07Z
```

Validation (`ng-validate-neural-atlas-inkling2-model-atlas-v3`) returned
`valid: true`, `layer_count: 24`, `visit_state_count: 49`,
`captured_visit_count: 49`, `not_measured_visit_count: 0`,
`g5_cell_count: 9`, `module_tap_measured_vector_count: 3746`,
`module_tap_abstained_vector_count: 24`, `subblock_visit_count: 48`,
`loop_pass_layer_count: 12`, `cross_tap_identity_identical: true`,
`authority_state: VIEW_ONLY`, `scientific_claim_ready: false`.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `index.html` | 1,370,912 | `2803605d2cf4a8854de6df39b6df55858a7b5c4d3142bbba532b861c1bd3c2dc` |
| `inkling2_model_atlas_read_model.json` | 1,363,743 | `88163e480fdda675530073cc42b49a525ff246a4efab3cf3f972f14a375590dc` |
| `validation.json` | 1,146 | `f29531b8764ad438c7ae2fb09a363f91333a2a044e8e9240720967c6cf02854c` |
| `manifest.json` | 840 | `829b165988bd7089d3c601bbba3bbf51b71db64fde6aa45d1b80598294a95cba` |

Folio cartography export from the v3 read model:

```sh
uv run ng-export-neural-atlas-folio-input \
  --repo-root . \
  --read-model ~/Research/neural-geometry-lab/reports/2026-12-27-inkling2-model-atlas-v3/inkling2_model_atlas_read_model.json \
  --output ~/Research/neural-geometry-lab/reports/2026-12-27-inkling2-model-atlas-v3/inkling2_folio_cartography_input.json \
  --seed 42
```

Receipt: `valid: true`, `atlas_id: inkling2-mini-oq4e-mtp-v3-folio-spine`,
`visit_folio_count: 49`, `measured_folio_count: 48`,
`abstained_folio_count: 1`, `anchor_count: 26`,
`canonical_sha256: 35da2b8f77a14c5301f8e63df677d328121c5fb850fbcb4e42e7c8336b71551c`,
`authority_state: NO_AUTHORITY`, `execution_authorized: false`.
Visit 0 is abstained by the Folio policy because only 2 measured groups are below
its 4-group B-spline support threshold.

### v4 Inkling Model Atlas (long-context module taps and MoE routing, 2026-12-28 UTC)

Built outside Git from the four real aggregate-only inputs (preserved v2
experiment package, full-model capture v2 package, module-tap capture v1
package, and long-context module-tap/routing capture v2 package):

```sh
uv run ng-build-neural-atlas-inkling2-model-atlas-v4 \
  --repo-root . \
  --inkling2-package-dir ~/Research/neural-geometry-lab/reports/2026-12-26-inkling2-mini-g4-g5-v2/package \
  --capture-package-dir ~/Research/neural-geometry-lab/reports/2026-12-27-inkling2-model-atlas-capture-v2/package \
  --module-tap-package-dir ~/Research/neural-geometry-lab/reports/2026-12-27-inkling2-module-tap-capture/package \
  --long-context-tap-package-dir ~/Research/neural-geometry-lab/reports/2026-12-27-inkling2-module-tap-capture-v2/package \
  --output-dir ~/Research/neural-geometry-lab/reports/2026-12-27-inkling2-model-atlas-v4 \
  --created-at 2026-12-28T02:53:49Z
```

Validation (`ng-validate-neural-atlas-inkling2-model-atlas-v4`) returned
`valid: true`, `layer_count: 24`, `visit_state_count: 49`,
`captured_visit_count: 49`, `not_measured_visit_count: 0`,
`g5_cell_count: 9`, `module_tap_measured_vector_count: 3746`,
`module_tap_abstained_vector_count: 24`,
`long_context_prompt_count: 16`,
`long_context_measured_vector_count: 285`,
`long_context_abstained_vector_count: 5`,
`long_context_routing_observation_count: 768`,
`long_context_sliding_window_active: true`,
`long_context_unique_experts_total: 119`,
`subblock_visit_count: 48`, `loop_pass_layer_count: 12`,
`cross_tap_identity_identical: true`, `authority_state: VIEW_ONLY`,
`scientific_claim_ready: false`.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `index.html` | 1,750,655 | `11ce798b0aecd4783b3f28ea1787a5e4e5c2219cbf8eb835c5b9aa0be893a798` |
| `inkling2_model_atlas_read_model.json` | 2,182,671 | `87ea77fa6dd70da8a60d781e34f03098fa8d416ccfae7c3bd9708674cad8540d` |
| `validation.json` | 1,421 | `bd63dcc05822a7ffff76161abec6f7eb95ede7711b065f5bc312f99a358f8cc4` |
| `manifest.json` | 840 | `b22a73e1b0ce823e9ad209a34b66c35deed6d98b1776c850dc2354fcfc71f60b` |

Folio export from the v4 read model (`ng-export-neural-atlas-folio-input`,
`--seed 42`): `valid: true`, `atlas_id:
inkling2-mini-oq4e-mtp-v4-folio-spine`, `visit_folio_count: 49`,
`measured_folio_count: 48`, `abstained_folio_count: 1`,
`anchor_count: 26`, canonical
`d1f64df5d87233357654681a499990d22f1f316137301e1d73b61b792f624ef9`,
output `inkling2_folio_cartography_input.json` (403,003 bytes, SHA-256
`6d13f40ad95c235c90959a081970c0ea6494012cafe049ab05dbae5ddbb5ec2d`).

## Risks and rollback

| Risk | Control | Rollback |
| --- | --- | --- |
| Catalog drifts from checkpoint | Catalog is pinned by canonical SHA-256 and revalidated against frozen config/index constants; observer digests already pin the files | Remove catalog + module + tests; no checkpoint state changes |
| Atlas implies measurements for unmeasured visits | Every one of 49 visit states carries explicit `NOT_MEASURED`; no imputation; `38/49` blocker visible | Delete read model/package; source packages untouched |
| Live capture accidentally authorized | All protocol flags false; CLI refuses before any path/model access without the explicit flag; no one-shot has been run | Delete the capture module/protocol; no model state changed |
| Frozen Neural Atlas bundle disturbed | New surface is standalone; the seven-route bundle and its contract are untouched | Delete new files only |
| Scientific overclaim | Contract, read model, HTML, and ledger all state the E2 exact-roster ceiling and every non-claim | Remove surface; v2 result record stays unchanged |
