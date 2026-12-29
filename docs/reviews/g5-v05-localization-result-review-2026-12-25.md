# G5 v0.5 fixed-map localization one-shot result review

Date: 2026-12-25
Disposition: `G5_V05_ONE_SHOT_COMPLETED_NO_ELIGIBLE_FINAL_TOKEN_CANDIDATE_CELL`
Retry disposition: `NO_RETRY`

## Executive conclusion

The owner-authorized G5 v0.5 one-shot ran once on the M5 Pro and published a valid aggregate-only package. The process exited with status `2`, which the frozen contract defines as a completed result with no eligible final-token candidate cell (`candidate_final_token_cell_count = 0`, `scientific_candidate_found = false`). No failure receipt was written because the package completed atomically.

The frozen G4 v0.4 formal-v1 affine-ridge fixed map did not pass the frozen localization predictive gate in any of the eight neighboring final-token cells or in the penultimate-token observer ablation cell. Four cells were classified `control_equivalent_neighbor`; five were classified `partial_or_heterogeneous_neighbor`. Every cell failed `predictive_gate_passed` with only `2/6` primary groups within the `0.50` tolerance (`1/6` in the observer-ablation cell), against the required `4/6`.

This is a completed negative/null localization result bounded to the nine frozen cells, the 26 opened G4 v0.4 groups, and the exact pinned Pythia-410M snapshot. It does not establish that the G4 fixed map is globally non-reducible, that other layers or prompt families fail, or that any broader claim is false. The four sealed `letters` replication groups remain sealed. Retry under v0.5 is forbidden.

## Exact source binding

| Field | Frozen value |
| --- | --- |
| One-shot run ID | `pythia410m-g5-localization-20261225-v0.5` |
| Package ID | `g5-scientific-cd9be85b-b3e1-47f0-955f-ab5dc7cbeb9a` |
| Package manifest SHA-256 | `413fe3bafa566fe067ba6293dcc7a37de6be0560e5ccff370cf84f1706a0795e` |
| Armed execution protocol SHA-256 | `2f27a129d60db48070fc1a31db0d842d3b6cd7d88d659de6a9f24a2b7f17c189` |
| Preflight receipt SHA-256 | `434443fa16031c88b3856a9bfe387da6404c3a47f7b232323fda907448c1939d` |
| Attempt receipt SHA-256 | `d1ebef20aa88488311a953030bd3cac180b9eda9240a8a0e72427e2a439e44c5` |
| Run log SHA-256 | `e9f8ff30cf5411ef5462bb4cea53f5d0aa364507473899160e8e83da4f587438` |
| Producer commit | `e33b0816996fd36e3c39e2d9d532b10e306a77d2` |
| Consumer commit | `8dacd4b9c96ff9750c172622a1585e20755ed347` |
| Design protocol v0.5 SHA-256 | `83f8e24f8fc84bae1dfb95c976229e1867187bad0aefd0c612135d55698c886d` |
| Consumer execution binding v0.5 SHA-256 | `287096500fcd529d56950d551b0dac290e68f7cc174105ebb1d7fa9e256f4a08` |
| Model attestation manifest SHA-256 | `050468e3d0b578546ab4b6d76ea4592a6b99391f8e57c3f1e643386d50ff8fcc` |
| Host | `Zacs-MacBook-Pro.local` (Apple M5 Pro, 18 cores, 25,769,803,776 bytes unified memory, macOS 26.6) |
| Runtime | Python `3.12.13`, Torch `2.12.0`, Transformers `5.8.1`, NumPy `2.4.5`, device `cpu`, precision `torch.float16` |
| Timing | started `2026-12-26T02:53:09.373127Z`, completed `2026-12-26T03:02:16.312555Z` |
| Phase seconds | byte revalidation `2.905`, model load `4.374`, model forward `98.549`, direct replay `437.116`, cell evaluation `0.0027` |
| Peak RSS | `1,374,339,072` bytes |

The package is outside Git at `$NG_LAB_ROOT/system-resonance/g5/2026-12-25-pythia410m-g5-v0.5/package` on the M5 Pro. The eight package files and their SHA-256 values are:

| Package file | SHA-256 |
| --- | --- |
| `execution/measurement_lock.json` | `43c35b1e5ed5cc3c1453999b855e9075b0cc3841cf7563c3f23c6989569637fa` |
| `records/cell_group_records.jsonl` | `c1cb316d83734aa2a84bd236d53f6ed856872a93ee02e3ec71e3cfe23948fa81` |
| `results/cell_results.json` | `2c427c6662371ae0b3d245aafb6d16f64d6e0cbced9787857076107d623ed16b` |
| `cost/cell_cost_ledger.json` | `c7cd48ccfeaff16dcb9840f26de15212fcf317e9d55a42605c47cc8b8fee5aea` |
| `conformance/checks.json` | `545539e6a15f48a8310c0e1989704eb950caacb9970d22a65c3d559839a2de42` |
| `provenance/provenance.json` | `7f17aeb3e0550cf6611b019ed3c2e4dd11e8b42e950a6feb045c6492f485fc05` |
| `operations/telemetry.json` | `07eee36e7f7961d1d4cca9760fd6f712747b87cb059741b3175d26391110f8b9` |
| `package_manifest.json` | `413fe3bafa566fe067ba6293dcc7a37de6be0560e5ccff370cf84f1706a0795e` |

## What happened

1. The v0.4 one-shot (`pythia410m-g5-localization-20261224-v0.4`) had been consumed and failed on 2026-12-25 during scientific record validation (`ValueError: G5 scientific prompt or pair counts drifted`) because `pair_count` counts structure distance units rather than source prompts. That repair is `4c41219` in `neural-geometry`.
2. The v0.5 successor protocol set was added and merged: `neural-geometry` PR #32 (`e33b081`) and `systems-resonance` PR #10 (`8dacd4b`). It preserves the frozen G4 v0.4 map, the 9-cell design, the 26 opened groups, the 234 observations, and the 4 sealed `letters` replication groups, and hash-binds the consumed and failed v0.4 one-shot (`failure_receipt_sha256 = 07a9ee6c…`, `armed_protocol_sha256 = abbcf785…`) as a no-retry predecessor.
3. On the M5 Pro, the pinned Pythia-410M cache was byte-validated against the frozen attestation package (`valid = true`, 8 files, `1,824,952,788` bytes, official Hub verification passed) and the v0.5 consumer binding validated with the producer checkout (`producer_files_verified = true`, `producer_git_ancestry_verified = true`, `valid = true`).
4. The outside-Git v0.5 armed protocol (`2f27a129…`) and preflight receipt (`434443fa…`) were written under the owner-authorized one-shot instruction. The guarded producer command then consumed the one-shot, wrote the attempt receipt, revalidated model bytes, loaded the model, generated 234 records across 26 opened groups and 9 cells, evaluated the frozen map, and atomically published the package.
5. All 16 required conformance checks passed (`all_required_checks_passed = true`). Exit status was `2` because no eligible final-token candidate cell was found. The authorization is consumed and `retry_under_same_protocol_authorized = false`.

## Per-cell result

`classification_counts = {"control_equivalent_neighbor": 4, "partial_or_heterogeneous_neighbor": 5}`. Every cell has `tolerance = 0.5`, `claim_bearing_group_count = 6`, `complete_group_count = 26`, and `predictive_gate_passed = false`.

| Cell | Classification | Candidate macro error | Source persistence | Training mean | Permutation null | Flat ablation | Groups within 0.50 | Beats all controls | Cost gate | Atlas eligible |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `fixed-gap-12__layer04-to16` | `control_equivalent_neighbor` | 0.802344 | 0.791992 | 1.828599 | 1.874642 | 10171569.797 | 2/6 | false | true | true |
| `fixed-gap-12__layer06-to18` | `control_equivalent_neighbor` | 0.801526 | 0.777846 | 1.818357 | 1.863759 | 10171569.777 | 2/6 | false | true | true |
| `fixed-gap-12__layer08-to20` | `control_equivalent_neighbor` | 0.855823 | 0.812395 | 1.831597 | 1.874032 | 10171569.775 | 2/6 | false | true | true |
| `fixed-gap-12__layer10-to22` | `control_equivalent_neighbor` | 0.928638 | 0.778968 | 1.903725 | 1.946753 | 10171569.797 | 2/6 | false | true | true |
| `fixed-target-24__layer08-to24` | `partial_or_heterogeneous_neighbor` | 0.780480 | 0.787273 | 1.810843 | 1.857201 | 10171569.261 | 2/6 | true | true | true |
| `fixed-target-24__layer10-to24` | `partial_or_heterogeneous_neighbor` | 0.780374 | 0.784944 | 1.810843 | 1.857189 | 10171569.529 | 2/6 | true | true | true |
| `fixed-target-24__layer14-to24` | `partial_or_heterogeneous_neighbor` | 0.777819 | 0.820017 | 1.810843 | 1.858392 | 10171570.099 | 2/6 | true | true | true |
| `fixed-target-24__layer16-to24` | `partial_or_heterogeneous_neighbor` | 0.778793 | 0.832669 | 1.810843 | 1.858452 | 10171570.422 | 2/6 | true | false | true |
| `observer-ablation__layer12-penultimate-to24-final` | `partial_or_heterogeneous_neighbor` | 0.929601 | 1.028000 | 1.810843 | 1.852654 | 10171569.813 | 1/6 | true | true | false |

In five cells the candidate's macro error was lower than all four controls, but it still failed the absolute tolerance gate (`2/6` groups within `0.50`, or `1/6` for the observer ablation), so no cell is an eligible pocket candidate.

## Claim adjudication

Supported by this result:

- The G5 v0.5 one-shot executed once under a source-bound armed protocol, with a complete 234-record table, all 16 checks passing, sealed replication untouched, and an atomic aggregate-only package.
- Under the frozen 9-cell / 26-group design and the frozen G4 v0.4 fixed map, zero cells met the preregistered pocket-candidate gate.
- The G4 v0.4 fixed-map candidate remains confined to its original exact-roster cell; no neighboring final-token cell or penultimate-token observer ablation cell qualifies.

Not established:

- That the map or reducibility pocket is globally absent, or that other layers, prompt families, or models would fail.
- Fresh-prompt generalization, replication (the four sealed `letters` groups remain sealed), scaling, allometry, mechanism, a resonance episode, measured operational savings, atlas admission, or product readiness.
- Any retry authority: the v0.5 one-shot is consumed, `retry_under_same_protocol_authorized = false`, and the consumed v0.4 attempt remains no-retry.

## Preserved findings and limitations

- The producer package validator `ng-validate-system-resonance-g5-localization-package` accepts the published package (`valid = true`, `record_count = 234`, `cell_count = 9`, `replication_opened = false`, `scientific_candidate_found = false`).
- The independent consumer structural replay `system-resonance-validate-neural-g5-v05-execution --validate-package` rejects the real producer package with `ValueError: G5 v0.5 package must reference this consumer binding for roster and semantics`. The producer provenance schema does not emit `consumer_binding_sha256`, and the consumer structural replay also expects the consumer binding's own `claims_not_supported` list. This is a pre-existing producer/consumer structural-replay schema gap first exposed by the first completed G5 package; no post-result validator was modified to change an outcome. It is recorded for a separately versioned consumer fix.
- The model snapshot attestation package in the M5 Pro lab cache validated (`valid = true`, 8 files, `1,824,952,788` bytes) before the run; the run itself revalidated the bytes before deserialization.
- Peak RSS was `1.37 GB` and the run took about 9 minutes 7 seconds on the M5 Pro (mostly deterministic direct replay, `437.1 s`).

## No-retry boundary

The v0.5 attempt is preserved without retry. Any further G5 measurement requires a new versioned protocol with a fresh run ID, fresh preflight receipt, and separate explicit owner one-shot authorization; it may not modify or rerun the consumed v0.5 package.

## Validation boundary

The published package and the frozen strings above can be checked only on the M5 Pro outside Git:

```sh
cd ~/Projects/invariant-lab-stack/neural-geometry
LAB="$HOME/Research/neural-geometry-lab/system-resonance/g5/2026-12-25-pythia410m-g5-v0.5"
uv run ng-validate-system-resonance-g5-localization-package \
  --consumer-repo-root ../systems-resonance \
  --protocol "$LAB/execution-protocol.armed.v0.5.json" \
  --design-protocol ../systems-resonance/protocols/neural-geometry-pythia410m-g5-fixed-map-localization-preregistration.v0.5.json \
  --package-dir "$LAB/package"
```

Routine neural-geometry validation does not access the model cache or the outside-Git package; `tests/test_g5_v05_result_review.py` pins the frozen values recorded in this document.
