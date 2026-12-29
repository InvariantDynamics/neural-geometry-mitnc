# G5 v0.6 fixed-map localization one-shot result review

Date: 2026-12-25
Disposition: `G5_V06_ONE_SHOT_COMPLETED_SEVEN_OF_NINE_CANDIDATE_FIXED_MAP_NEIGHBOR_CELLS`
Retry disposition: `NO_RETRY`

## Executive conclusion

The owner-authorized G5 v0.6 one-shot ran once on the M5 Pro and published a valid aggregate-only package.
The process exited with status `0` and reported `scientific_candidate_found = true` with `candidate_final_token_cell_count = 7` out of 9 cells.

This is the first G5 execution in the formal-v1 metric basis: the v0.5 run had silently used the legacy G3R v0 proxy vector `[PS, SO, LGD, PSE]` instead of the formal-v1 G4 vector `[PSE_v1, Spearman_fidelity, LGD_v1, neighbor_edge_recall]`.
With the basis corrected, 7 of the 8 neighboring final-token cells meet the preregistered pocket-candidate gate (predictive gate plus positive cost gate): all four `fixed-gap-12` cells (source layers 4, 6, 8, 10 to targets 16, 18, 20, 22) and three `fixed-target-24` cells (source layers 8, 10, 14 to layer 24).
One further cell (`fixed-target-24__layer16-to24`) passes the predictive gate but fails the cost gate (`shortcut_gain = -0.1424`).
The penultimate-token observer-ablation cell fails the predictive tolerance (`macro_error = 0.599954 > 0.50`) and remains atlas-ineligible.

The four sealed `letters` replication groups remain sealed (`replication_opened = false`).
Retry under v0.6 is forbidden.
No fresh-prompt generalization, replication, scaling, allometry, mechanism, resonance, measured-savings, atlas-admission, or product-readiness claim is supported.

## Exact source binding

| Field | Frozen value |
| --- | --- |
| One-shot run ID | `pythia410m-g5-localization-20261225-v0.6` |
| Package ID | `g5-scientific-794b42f1-74ec-4ad8-8a91-abc6fe765f03` |
| Package manifest SHA-256 | `0d8e4888479a97d864d405094a6bea1070722db7d8053702930bbff6f0d2de30` |
| Armed execution protocol SHA-256 | `a9139e12664119dff527bdacc6fc2b19afdb64280242ab049b12c8c15c5d8eb9` |
| Preflight receipt SHA-256 | `0406b6ebe3901424a3912e1b8eee19e6e03adf263ed9d75e64cafb96519a1468` |
| Preflight binding SHA-256 | `dc99ddfb89532675049cb08e6ed8e71c29272a6913dd268bd2410b3872bdf48a` |
| Attempt receipt SHA-256 | `c90fb5cd99bc5ae2c3ed468f5f04b60655f1240105cbaef1d550723616a099b8` |
| Run log SHA-256 | `5b8f2ef72ae160047b09bf44e01d3b948cbb0571dd40a7381f6c87ade6d4ce27` |
| Producer commit | `24da0f454d8c9c4263ae691d342c138681c5a1c9` |
| Consumer commit | `3ad0bb1f8c182b0d5a56ef9540fc78da157d15af` |
| Design protocol v0.6 SHA-256 | `b9bbd4cb4550ef049775c021af87b11d9c9e753562d815a352efe6e2094341d3` |
| Consumer execution binding v0.6 SHA-256 | `53f66fc250d3fa90574d816554fb271d449c3e97286b0203fe4fc58669805d4f` |
| Model attestation manifest SHA-256 | `050468e3d0b578546ab4b6d76ea4592a6b99391f8e57c3f1e643386d50ff8fcc` |
| Host | `Zacs-MacBook-Pro.local` (Apple M5 Pro, 18 cores, 25,769,803,776 bytes unified memory, macOS 26.6) |
| Runtime | Python `3.12.13`, Torch `2.12.0`, Transformers `5.8.1`, NumPy `2.4.5`, device `cpu`, precision `torch.float16` |
| Timing | started `2026-12-26T05:08:35.448833Z`, completed `2026-12-26T05:17:15.382446Z` |
| Phase seconds | byte revalidation `3.140`, model load `3.923`, model forward `94.025`, direct replay `414.325`, cell evaluation `0.0025` |
| Peak RSS | `1,387,511,808` bytes |

The package is outside Git on the M5 Pro at `$NG_LAB_ROOT/system-resonance/g5/2026-12-25-pythia410m-g5-v0.6/package`.
Its eight files are:

| Package file | SHA-256 |
| --- | --- |
| `execution/measurement_lock.json` | `bc22b4c0b7ffaa1a6e4a29f7b408802c55a819c6a2dd8eb4fcbf6c483f3248c0` |
| `records/cell_group_records.jsonl` | `680f164b26bcffeb005617a7fd37b79f111b1e501a43be24069514c2658b6f2e` |
| `results/cell_results.json` | `7245d5b71ef8fc43e6b1e353945504a3871e9aaeb8216c9c08afc4a6225f4f89` |
| `cost/cell_cost_ledger.json` | `c7cd48ccfeaff16dcb9840f26de15212fcf317e9d55a42605c47cc8b8fee5aea` |
| `conformance/checks.json` | `545539e6a15f48a8310c0e1989704eb950caacb9970d22a65c3d559839a2de42` |
| `provenance/provenance.json` | `6414b0d88ccd377c84beee8d8c960b292dde01180348048241968aeda2e822fb` |
| `operations/telemetry.json` | `7ae54669e36a22333fea786663dd4782722f17747bea066212f56bf72e388768` |
| `package_manifest.json` | `0d8e4888479a97d864d405094a6bea1070722db7d8053702930bbff6f0d2de30` |

## What happened

1.
The consumed v0.5 one-shot and its metric-basis diagnosis (G5 used the legacy v0 proxy vector, `LGD == PSE` in all 234 records) led to the v0.6 successor protocol set in `systems-resonance` PR #12 (`3ad0bb1`) and `neural-geometry` PR #34 (`24da0f4`).
2.
The v0.6 producer computes formal-v1 vectors with `formal_v1_metric_vector_at_token` and validates metric metadata in `validate_scientific_records`.
All 234 v0.6 records carry `metric_names = ["PSE_v1", "Spearman_fidelity", "LGD_v1", "neighbor_edge_recall"]`, `local_radius = 1.0`, a finite positive `scale_fit`, and zero `LGD == PSE` rows.
Median z-scores against the G4 training normalizer are within `[-0.22, +0.26]`; only `8/234` input rows and `18/234` target rows fall outside the G4 observed range in any component (v0.5: `173/234` input, `198/234` target; median z up to `+3.67`).
3.
On the M5 Pro, the Pythia-410M cache was byte-validated against the frozen attestation package, the v0.6 design and consumer binding were validated against the merged producer and consumer checkouts, the armed protocol and preflight receipt were written outside Git, and the guarded producer ran once.
4.
All 16 required conformance checks passed (`all_required_checks_passed = true`).
The attempt receipt was written before model load (`authorization_consumed = true`), all 234 records were generated for 26 groups x 9 cells, and the package was published atomically.
Exit status was `0` because at least one eligible final-token candidate cell was found.

## Per-cell result

`classification_counts = {"candidate_fixed_map_neighbor": 7, "predictive_only_neighbor": 1, "partial_or_heterogeneous_neighbor": 1}`.
Every cell has `tolerance = 0.5`, `claim_bearing_group_count = 6`, `required_groups_within_tolerance = 4`, and `complete_group_count = 26`.

| Cell | Classification | Candidate macro err | Structured subgroup | Control subgroup | Groups within 0.50 | Persistence | Training mean | Permutation | Flat ablation | Pred gate | Cost gate | Atlas eligible |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `fixed-gap-12__layer04-to16` | `candidate_fixed_map_neighbor` | 0.364572 | 0.457845 | 0.271299 | 4/6 | 0.373704 | 1.090631 | 1.123224 | 10171568.716 | true | true | true |
| `fixed-gap-12__layer06-to18` | `candidate_fixed_map_neighbor` | 0.341557 | 0.415524 | 0.267590 | 5/6 | 0.476725 | 1.307243 | 1.350545 | 10171568.876 | true | true | true |
| `fixed-gap-12__layer08-to20` | `candidate_fixed_map_neighbor` | 0.277675 | 0.353259 | 0.202091 | 5/6 | 0.595797 | 1.151434 | 1.191441 | 10171568.887 | true | true | true |
| `fixed-gap-12__layer10-to22` | `candidate_fixed_map_neighbor` | 0.307530 | 0.351806 | 0.263254 | 5/6 | 0.599580 | 1.054300 | 1.090831 | 10171568.744 | true | true | true |
| `fixed-target-24__layer08-to24` | `candidate_fixed_map_neighbor` | 0.306903 | 0.458774 | 0.155033 | 5/6 | 0.622711 | 1.068822 | 1.110428 | 10171568.260 | true | true | true |
| `fixed-target-24__layer10-to24` | `candidate_fixed_map_neighbor` | 0.298408 | 0.428928 | 0.167888 | 5/6 | 0.511911 | 1.068822 | 1.107627 | 10171568.529 | true | true | true |
| `fixed-target-24__layer14-to24` | `candidate_fixed_map_neighbor` | 0.398415 | 0.571371 | 0.225459 | 4/6 | 0.614031 | 1.068822 | 1.108406 | 10171569.099 | true | true | true |
| `fixed-target-24__layer16-to24` | `predictive_only_neighbor` | 0.422752 | 0.589344 | 0.256161 | 5/6 | 0.662232 | 1.068822 | 1.108707 | 10171569.422 | true | false | true |
| `observer-ablation__layer12-penultimate-to24-final` | `partial_or_heterogeneous_neighbor` | 0.599954 | 0.915950 | 0.283958 | 5/6 | 0.706547 | 1.068822 | 1.093427 | 10171568.813 | false | true | false |

Additional frozen readouts:
- Per-component normalized RMSE across the 54 cell-group rows (formal-v1 order `PSE_v1`, `Spearman_fidelity`, `LGD_v1`, `neighbor_edge_recall`): `[0.2947, 0.6648, 0.3026, 0.4835]`.
- Cost ledger `shortcut_gain`: `+0.263062` for all four `fixed-gap-12` cells, `+0.550755` (`layer08-to24`), `+0.417225` (`layer10-to24`), `+0.080757` (`layer14-to24`), `-0.142382` (`layer16-to24`), `+0.263076` (observer ablation).
- Failing claim-bearing groups inside the seven candidate cells are `clock_hours_v0` (3 cells), `months_offset_addition_multitemplate_answered_v0` (5 cells), and `mod10_residues_v0` (`fixed-target-24__layer14-to24`); all three shuffled controls pass within tolerance in every cell.

## Claim adjudication

Supported by this result:

- Under the frozen 9-cell / 26-group design and the frozen G4 v0.4 formal-v1 affine-ridge map, seven of nine cells (all four `fixed-gap-12` cells and `fixed-target-24` layers 8, 10, 14) are pocket-candidate cells: they pass both the predictive gate and the positive cost gate.
- `fixed-target-24__layer16-to24` passes the predictive gate but has negative shortcut gain (`-0.142382`), so it is predictive-only.
- The penultimate-token observer-ablation cell does not pass the predictive gate (`macro_error = 0.599954 > 0.50`, though 5/6 groups are within `0.50`), and it remains ineligible for atlas scope expansion by frozen design.
- Direct replay is exact across all 234 records, all 16 required checks pass, the four sealed `letters` replication groups remain sealed, and no raw prompt/logit/hidden-state payload is persisted.

Not established:

- Fresh-prompt generalization, replication, scaling, allometry, a causal mechanism, a resonance episode, measured operational savings, atlas admission, operational readiness, or product promotion.
- Global computational reducibility, or that the fixed map transfers outside the exact 9 cells over the 26 opened G4 v0.4 groups.
- Any retry: the v0.6 one-shot is consumed (`retry_under_same_protocol_authorized = false`), and the consumed v0.5 and v0.4 one-shots remain no-retry.

## Preserved limitations

- The producer package validator `ng-validate-system-resonance-g5-localization-package` accepts the published package (`valid = true`, `candidate_final_token_cell_count = 7`, `scientific_candidate_found = true`, `record_count = 234`, `cell_count = 9`, `replication_opened = false`).
- The independent consumer structural replay `system-resonance-validate-neural-g5-v06-execution --validate-package` initially rejected this package with `ValueError: G5 v0.6 scientific artifact binding failed`.
  The producer manifest stores `artifacts` keyed by role (`measurement_lock`, `records`, ...) with `{path, sha256, size_bytes}`, while the consumer `_artifact_hashes(package_dir)` built a path-keyed `{sha256, size_bytes}` mapping without `path`.
  This pre-existing consumer structural-replay schema mismatch was fixed in a separate follow-up systems-resonance change (role-keyed `PACKAGE_ARTIFACT_ROLES` with `path`, `sha256`, `size_bytes`); re-running the consumer structural replay against the preserved package now returns `valid = true` with `record_count = 234`, `group_count = 26`, `cell_count = 9`, and `replication_opened = false`.
  The producer result and the published package are unchanged.
- The v0.5 metric-basis diagnosis and its reproducible script remain outside Git at `$NG_LAB_ROOT/reports/2026-12-25-g5-v05-metric-basis-diagnosis/`.

## Validation boundary

The published package can be checked only on the M5 Pro outside Git:

```sh
cd ~/Projects/invariant-lab-stack/neural-geometry
LAB="$HOME/Research/neural-geometry-lab/system-resonance/g5/2026-12-25-pythia410m-g5-v0.6"
uv run ng-validate-system-resonance-g5-localization-package \
  --consumer-repo-root ../systems-resonance \
  --protocol "$LAB/execution-protocol.armed.v0.6.json" \
  --design-protocol ../systems-resonance/protocols/neural-geometry-pythia410m-g5-fixed-map-localization-preregistration.v0.6.json \
  --package-dir "$LAB/package"
```

Routine neural-geometry validation does not access the model cache or the outside-Git package; `tests/test_g5_v06_result_review.py` pins the frozen values recorded in this document.
