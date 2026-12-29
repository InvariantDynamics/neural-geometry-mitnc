# Inkling-2-Mini full-model capture v2 one-shot result review

Date: 2026-12-27
Disposition: `INKLING2_FULL_MODEL_CAPTURE_V2_ONE_SHOT_PASS_49_VISIT_STATES_WITH_24_VISIT0_ABSTENTIONS`
Retry disposition: `NO_RETRY_UNDER_V2`

## Executive conclusion

The owner-authorized v2 full-model capture one-shot
(`pythia410m-inkling2-mini-model-atlas-capture-20261227-v2`) ran once on the
M1 Max and published a valid aggregate-only four-file capture package:

- Package ID: `inkling2-model-atlas-capture-e8696a3d-bd6a-4b30-bed4-8b079ad5c998`
- Protocol: `neural_geometry_inkling2_model_atlas_capture_protocol_v2`
  (canonical SHA-256 `608d3ab8…`, file SHA-256 `4358a091…`)
- 26 opened G4 v0.4 groups × 49 visit states = 1,274 group-visit cells:
  - `1250` `MEASURED_VECTOR`
  - `24` `ABSTAIN_IDENTICAL_UNIT_STATES` (visit 0 for the 24 groups whose
    structure units share identical final-token template tuples)
  - `0` visit states with no measured group: visit 0 has `2` measured groups
    (`measured_group_count = 2`, `abstained_group_count = 24`); visits `1..48`
    have `26` measured groups each.
- Repeated-forward determinism across all 49 visit states:
  `max_absolute_difference = 0.0`.
- No prompt text, hidden states, logits, or weights were persisted.

The v2 Inkling Model Atlas was then built from this capture package plus the
preserved v2 experiment package and validated:

- `sno.neural_atlas_inkling2_model_atlas.v2`, `valid: true`,
  `view: VIEW_ONLY`, `scientific_claim_ready: false`;
- `24` layers, `49` visit states, `0` not measured, `9` G5 cells,
  `12` loop-core layers, `87` source bindings;
- `overlap_vector_max_absolute_difference = 0.0` across the 11 visit states
  shared with the preserved v2 experiment package (26 groups × 11 visits);
- `identical_prelude_check.identical = true`, `max_absolute_difference = 0.0`
  for visits `6/18/30` over all 26 groups;
- loop dynamics: layer 6 pass transitions are `zero_delta = true` (visits
  `6`, `18`, `30` capture the identical prelude state); layers `7..17` are
  measured with nonzero pass-to-pass differences.

This is E1 aggregate capture evidence over the frozen 26-group roster. It does
not establish cross-model transfer, fresh-prompt generalization, replication
(the four `letters` groups remain sealed), scaling, allometry, mechanism,
resonance, measured operational savings, atlas admission, or product
readiness. The v2 capture one-shot is consumed and may not be retried.

## Exact source binding

| Field | Frozen value |
| --- | --- |
| One-shot run ID | `pythia410m-inkling2-mini-model-atlas-capture-20261227-v2` |
| Capture package ID | `inkling2-model-atlas-capture-e8696a3d-bd6a-4b30-bed4-8b079ad5c998` |
| Capture protocol | `neural_geometry_inkling2_model_atlas_capture_protocol_v2` |
| Capture protocol canonical SHA-256 | `608d3ab8de90aac89ecd6406056c069f47d6ad879dcebffd43233904b04345f3` |
| Capture protocol file SHA-256 | `4358a091b952da9d5668b9e08b9fad59dc0925c320a203d3177a82fc7c5d36c2` |
| Superseded failed capture | `pythia410m-inkling2-mini-model-atlas-capture-20261227-v1` (`213afc5d…`, consumed/failed, no package) |
| Model | `Inkling-2-Mini-oQ4e-mtp`, 15 checkpoint files, `16,873,811,514` bytes, all digests verified |
| Host / runtime | local Apple M1 Max host, Apple M1 Max, 32 GiB, macOS 26.2; Python `3.11.18`, oMLX `0.8.9`, MLX `0.32.5` |
| Attempt window | `2026-12-27T22:50:00.512907Z` → `2026-12-27T23:01:14.349546Z` |
| Timings | model load `4.010 s`; generation `115.638 s`; 741 prompts; 12,771 active tokens |
| Attempt receipt SHA-256 | `e25b8fb76cc4cbbb4b3522531d88cc14d52439358f721e147d2b48a15c5b92c0` |
| Run log SHA-256 | `326d0baee4b146a9e8c238e651f7aa06d63860a5b9c610b4fd131c11f5c0c41d` |
| Capture package dir (M1 Max) | `~/neural-geometry-lab/runs/2026-12-27-inkling2-model-atlas-capture-v2/package` |
| Capture package copy (M5 Max) | `$NG_LAB_ROOT/reports/2026-12-27-inkling2-model-atlas-capture-v2/package` |

Exact command run on the M1 Max:

```sh
cd ~/neural-geometry-lab/code/neural-geometry
env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE PYTHONPATH=src \
  /opt/homebrew/Cellar/omlx/0.8.9/libexec/bin/python3.11 \
  -m neural_geometry.inkling2_model_atlas_capture_v2 \
  --repo-root . \
  --protocol protocols/measurement_contracts/neural_geometry_inkling2_model_atlas_capture_protocol_v2.json \
  --model-dir ~/.omlx/models/Inkling-2-Mini-oQ4e-mtp \
  --output-dir ~/neural-geometry-lab/runs/2026-12-27-inkling2-model-atlas-capture-v2/package \
  --attempt-receipt ~/neural-geometry-lab/runs/2026-12-27-inkling2-model-atlas-capture-v2/attempt-receipt.json \
  --failure-receipt ~/neural-geometry-lab/runs/2026-12-27-inkling2-model-atlas-capture-v2/failure-receipt.json \
  --authorize-inkling2-model-atlas-capture-one-shot-v2
```

The oMLX server model was unloaded before the capture and reloaded afterwards;
`/health` returned `loaded_count: 1`.

## Capture package file digests

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `inkling2_model_atlas_capture_plan.json` | 5,604 | `8ec72c58a2592e94ba25ca5d2fbc32cf64b08610a276f14a513a1f923d8171b3` |
| `inkling2_model_atlas_capture_visit_vectors.jsonl` | 182,295 | `812bff46fef46b2bb6ca2bec0d71e4fb829ea6d1f95a40be61e4b34ea6898ad6` |
| `inkling2_model_atlas_capture_summary.json` | 1,264 | `bf0d70715e793b8cf149a2bc7df124904593f7372af80c0b15869db2ba5ac5b5` |
| `inkling2_model_atlas_capture_manifest.json` | 2,357 | `158263b3c8a3e0f7994f2644d987de6c3a48d954d1543b385af596f4fe1adafe` |

Re-validation on the M5 Max (`ng-run-inkling2-model-atlas-capture-v2
--validate-package`) returned `valid: true`, `group_count: 26`,
`visit_state_count: 49`, `measured_vector_count: 1250`,
`abstained_vector_count: 24`,
`vector_status_counts = {"ABSTAIN_IDENTICAL_UNIT_STATES": 24, "MEASURED_VECTOR": 1250}`,
`authorization_consumed: true`, `replication_opened: false`,
`scientific_claim_ready: false`.

## Visit coverage and abstentions

- Visit `0` (`prelude`, layer `0`): `2` measured groups, `24`
  `ABSTAIN_IDENTICAL_UNIT_STATES` groups.
- Visits `1..48`: `26` measured groups each, `0` abstentions.
- The two measured visit-0 groups are the answer-bearing
  `months_offset_addition_multitemplate_answered*` groups, whose structure
  units have distinct final-token signatures; every other group has identical
  unit states at visit 0 because its structure units share the same
  final-token template tuple.
- No value is imputed; `visit_coverage` reports `measured_count = 49`,
  `abstained_count = 0` at visit level, and per-visit/per-group abstention
  counts are preserved in every visit row.

## v2 Inkling Model Atlas package

Built outside Git from the preserved v2 experiment package and the capture v2
package:

```sh
uv run ng-build-neural-atlas-inkling2-model-atlas-v2 \
  --repo-root . \
  --inkling2-package-dir ~/Research/neural-geometry-lab/reports/2026-12-26-inkling2-mini-g4-g5-v2/package \
  --capture-package-dir ~/Research/neural-geometry-lab/reports/2026-12-27-inkling2-model-atlas-capture-v2/package \
  --output-dir ~/Research/neural-geometry-lab/reports/2026-12-27-inkling2-model-atlas-v2 \
  --created-at 2026-12-27T23:03:17Z
```

Validated with `ng-validate-neural-atlas-inkling2-model-atlas-v2`: `valid: true`,
`layer_count: 24`, `visit_state_count: 49`, `captured_visit_count: 49`,
`not_measured_visit_count: 0`, `g5_cell_count: 9`,
`loop_core_layer_count: 12`, `identical_prelude_identical: true`,
`authority_state: VIEW_ONLY`, `scientific_claim_ready: false`.

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `inkling2_model_atlas_read_model.json` | 812,248 | `f9e62fd28f4e18fdf70afc10c9835b05e351f5ff36f244525b52871b3d55b93c` |
| `index.html` | 992,818 | `1369f3ae844cf1c2a7584f6afd1c940b2101468c5f6f8261b90e9ccee667890f` |
| `validation.json` | 1,022 | `216a5cb35fbb585c91bd97c93b0060edfeda67b19e85cc5a89a8487b904cd46c` |
| `manifest.json` | 840 | `cd28e7baaf11b7ac52d039a48f2ac14ed2fa1cb7de06e2499147d4065467890e` |

Result highlights in the read model:

- `visit_coverage.overlap_vector_max_absolute_difference = 0.0` between the 11
  visits in the preserved v2 experiment package and the full capture package.
- `loop_dynamics.identical_prelude_check`: `identical = true`,
  `max_absolute_difference = 0.0`, `group_count = 26`, `excluded_group_count = 0`.
- `loop_dynamics.layer_transitions`: 12 loop-core layers × 3 pass transitions
  (`0→1`, `1→2`, `0→2`) with 26 usable groups each. Layer 6 is zero-delta by
  construction (visits `6/18/30` are the same prelude state); layers `7..17`
  show nonzero pass-to-pass RMS differences.
- G4 nominal `PASS` with macro error `0.39248446609602466`; G5 `9/9`
  `candidate_fixed_map_neighbor`. These are unchanged from the preserved v2
  experiment package.

## Claim adjudication

Supported: the capture v2 one-shot captured all 49 visit states for all 26
opened groups as aggregate formal-v1 vectors with explicit visit-0 abstentions,
the package passes structural validation, and the v2 Atlas package is a valid
metadata-only read model over it.

Not established: any claim beyond the preserved exact finite-roster E2 result.
The capture is E1 aggregate evidence; it establishes no fresh-prompt
generalization, replication, scaling, allometry, mechanism, resonance, measured
operational savings, atlas admission, or product readiness.

## Validation boundary

Routine validation uses a fake runtime only and never loads the model. The
live capture was the single owner-authorized v2 execution on the M1 Max; its
output is preserved outside Git and was validated on the M5 Max without model
access.
