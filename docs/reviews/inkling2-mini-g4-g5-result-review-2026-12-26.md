# Inkling-2-Mini formal-v1 G4/G5 one-shot result review

Date: 2026-12-26
Disposition: `INKLING2_MINI_G4_G5_ONE_SHOT_CONFIRMATORY_PASS_NINE_OF_NINE_LOCALIZATION_CELLS`
Retry disposition: `NO_RETRY`

## Executive conclusion

The owner-authorized Inkling-2-Mini experiment ran once on the M1 Max and published a valid aggregate-only package (`inkling2-experiment-a490c9cb-62cb-4030-b93c-234652f97053`).
The nominal formal-v1 G4-style affine-ridge test (visit 24 final token to visit 48 final readout) passed its preregistered gates, and all nine G5-style localization cells were classified `candidate_fixed_map_neighbor`.

Three points must be read together with that outcome:

1.
**G4 nominal result.** Primary macro error `0.392484 <= 0.50`; `4/6` groups within `0.50` (required `4`); candidate beats source persistence (`0.620569`), training mean (`0.539475`), and flat-feature ablation (`0.522890`).
Target-permutation null `p = 0.000999`; coupled family-block permutation null `p = 0.001998` (see the correction note below).
The structured subgroup macro error is `0.524003` and the control subgroup is `0.260966`.
2.
**G5 localization.** All nine cells (`8->32`, `12->36`, `16->40`, `20->44`, `16->48`, `20->48`, `28->48`, `32->48`, and the `24` penultimate to `48` final observer ablation) passed the predictive and cost gates with candidate macro errors `0.310957` to `0.412233` and `4/6` to `6/6` groups within `0.50`.
3.
**Analysis correction.** The as-executed package's coupled family-block permutation null was computed by a buggy implementation (it permuted input and target rows together, leaving the fit unchanged).
The preserved package is not modified; the corrected replay from the same aggregate vectors gives `p = 0.001998` and leaves the G4 candidate metrics and the complete G5 table unchanged.

This is an exact finite-roster E2 result over the 26 opened G4 v0.4 prompt groups and nine frozen observer cells.
It does not establish fresh-prompt generalization, replication (the four `letters` groups remain sealed), scaling, allometry, mechanism, resonance, measured operational savings, atlas admission, or product readiness.
Retry under this protocol is forbidden.

## Exact source binding

| Field | Frozen value |
| --- | --- |
| One-shot run ID | `pythia410m-inkling2-mini-localization-20261226-v1` |
| Package ID | `inkling2-experiment-a490c9cb-62cb-4030-b93c-234652f97053` |
| Execution protocol canonical SHA-256 | `8b5b13bad11384c00a89743797e0a58bfd18a865ccebcf62bb21330d598f8691` |
| Execution protocol file SHA-256 | `c864b35baf7f7297e4d1df1f58585ab54d41c2e3ab7ca9a9da36594de42b268a` |
| Experiment-set contract canonical SHA-256 | `9ecfbbdb6a01890293147512cc2090812b8e3d6c4ba97499a141889bb0c16e0f` |
| Experiment-set contract file SHA-256 | `72b62013744561f3f7afd1191eb8d59add6f0b9721b94178766ee61f7832bd17` |
| Attempt receipt SHA-256 | `1594ba838900891f2fbbb9d71519e9a094209e5afd97c229ed6eaf8c8809abb3` |
| Run log SHA-256 | `c61333799825ddb9d2246d829276c182cd724b9bf0b4b05bc9aec715b0159582` |
| Model | `Inkling-2-Mini-oQ4e-mtp` (oQ4e mixed precision of `thinkingmachines/Inkling-2-Mini`), 26.389B total / 3.4B active |
| Model files | 15 files, `16,873,811,514` bytes, all SHA-256 digests verified before load |
| Producer code | `neural-geometry` commit `dd2215d`, merged as PR #38 `8175e4e` |
| Host | `local-m1max-host`, Apple M1 Max, 32 GiB unified memory, macOS 26.2 |
| Runtime | Python `3.11.18`, oMLX `0.8.9`, MLX `0.32.5`, mlx-lm `0.32.3.dev8+g0d4d3d04f`, mlx-vlm `0.8.1`, transformers `5.25.1`, numpy `2.3.5` |
| Execution window | `2026-12-26T18:22:45.792608Z` to `2026-12-26T18:31:15.027369Z` |
| Timing | generation `104.419 s`, model load `4.062 s`, analysis `0.396 s`; 741 prompts, 12,771 active tokens |
| Repeated-forward determinism | `max_absolute_difference = 0.0` across visits `[8,12,16,20,24,28,32,36,40,44,48]` |
| oMLX server state | model unloaded before the run and reloaded afterwards; `/health` reports `loaded_count = 1` |

Package files (outside Git at `~/neural-geometry-lab/runs/2026-12-26-inkling2-mini-g4-g5-v1/package` on the M1 Max):

| Package file | SHA-256 |
| --- | --- |
| `inkling2_plan.json` | `b3de4baf8ccdb18d3ecbb863617a38dcc54733dc03a134996ed8826d730a0c5a` |
| `inkling2_group_metric_vectors.jsonl` | `f94074211daf2b27303c8fc072075b692fb48e13bdfbea7e4ac43aff678375c5` |
| `inkling2_g4_result.json` | `a56b94585dccc56f1911e94e5b0006ec2680107be67a29a049fc28b677e2740e` |
| `inkling2_g5_result.json` | `6a3e4c03c0c4fee2bb495affbd9fb6a146267e5e1d3ed290f70e27d14fb942f6` |
| `inkling2_summary.json` | `06f3ce9cbfc820d215904dd1434f93cbc3faf9f5ebe51e4eb982b90476424978` |
| `inkling2_manifest.json` | `05d2ffeb7b26208117409d9afd71ef68fed01900d5d0c4cf5559cf62f646a3ed` |

## What happened

1.
The v0.6 Inkling protocol (`ec6bfaf7...`), experiment-set contract (`131a21bb...`), formal-v1 observer (`formal_v1_metric_vector_at_token`), and guarded runner were merged in `neural-geometry` PRs #37 and #38.
2.
On the M1 Max, the oMLX server model was unloaded, the checkpoint directory and all 15 file digests were validated, and the guarded runner was invoked with `--authorize-inkling2-experiment-one-shot-v1`.
It wrote the attempt receipt, loaded the model once, ran all 26 opened groups at batch size 1 with capture visits `[8,12,16,20,24,28,32,36,40,44]` plus final readout `48`, computed formal-v1 vectors (including the penultimate-token state at visit 24), and published the package atomically.
Exit status was `0`.
3.
The oMLX server model was reloaded after the run.
No prompt text, hidden states, logits, or weights were persisted; the package contains aggregate metric vectors and results only.

## Nominal G4-style result (visit 24 final token -> visit 48 final readout)

Selected penalty: `0.1`; calibration macro error: `0.276038`.

| Primary group | Control? | Group RMSE | Within 0.50 |
| --- | --- | ---: | --- |
| `g4_v04__clock_hours_shuffled_labels_v0` | yes | 0.143668 | yes |
| `g4_v04__clock_hours_v0` | no | 0.604078 | no |
| `g4_v04__mod10_residues_shuffled_labels_v0` | yes | 0.367188 | yes |
| `g4_v04__mod10_residues_v0` | no | 0.369318 | yes |
| `g4_v04__months_offset_addition_multitemplate_answered_shuffled_labels_v0` | yes | 0.272042 | yes |
| `g4_v04__months_offset_addition_multitemplate_answered_v0` | no | 0.598612 | no |
| **Macro (6 groups)** | 50% structured | **0.392484** | **4/6** |
| Structured subgroup (3) | | 0.524003 | |
| Control subgroup (3) | | 0.260966 | |

Controls:

| Control | Macro error | Gate |
| --- | ---: | --- |
| Same-cell source persistence | 0.620569 | candidate lower |
| Inkling2 training mean | 0.539475 | candidate lower |
| Flat-feature ablation (visit 24) | 0.522890 | candidate lower |
| Target permutation null (B=1000, seed 73021) | mean 0.544342; `p = 0.000999` | `p <= 0.05` |
| Coupled family-block permutation null (B=1000, seed 73021), corrected | mean 0.544666; `p = 0.001998` | `p <= 0.05` |

Rank checks passed (`train_input` cond `16.291`, `train_target` cond `11.741`, `flat_train` cond `18.569`, `primary_input` cond `36.941`); prompt uniqueness passed (`347` unique prompt texts; `14/6/6` roles; primary structured fraction `0.5`).

## G5-style localization (nine frozen cells)

`classification_counts = {"candidate_fixed_map_neighbor": 9}`; `scientific_candidate_found = true`.

| Cell | Candidate macro err | Structured | Control | Within 0.50 | Cost gain | Atlas eligible | Classification |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `fixed-gap-24__visit08-to32` | 0.355948 | 0.332476 | 0.379419 | 6/6 | 0.4666 | true | `candidate_fixed_map_neighbor` |
| `fixed-gap-24__visit12-to36` | 0.379806 | 0.346085 | 0.413527 | 5/6 | 0.4666 | true | `candidate_fixed_map_neighbor` |
| `fixed-gap-24__visit16-to40` | 0.356038 | 0.358168 | 0.353908 | 6/6 | 0.4666 | true | `candidate_fixed_map_neighbor` |
| `fixed-gap-24__visit20-to44` | 0.310957 | 0.336288 | 0.285626 | 6/6 | 0.4666 | true | `candidate_fixed_map_neighbor` |
| `fixed-target-48__visit16-to48` | 0.315535 | 0.290401 | 0.340670 | 6/6 | 0.7543 | true | `candidate_fixed_map_neighbor` |
| `fixed-target-48__visit20-to48` | 0.340804 | 0.402552 | 0.279056 | 6/6 | 0.6207 | true | `candidate_fixed_map_neighbor` |
| `fixed-target-48__visit28-to48` | 0.341955 | 0.386567 | 0.297343 | 6/6 | 0.2843 | true | `candidate_fixed_map_neighbor` |
| `fixed-target-48__visit32-to48` | 0.353504 | 0.419621 | 0.287387 | 5/6 | 0.0611 | true | `candidate_fixed_map_neighbor` |
| `observer-ablation__visit24-penultimate-to48-final` | 0.412233 | 0.401852 | 0.422615 | 4/6 | 0.4666 | false | `candidate_fixed_map_neighbor` |

Every cell beat all four controls (`same_cell_source_persistence`, `inkling2_training_mean`, `coupled_family_block_permutation_B1000_seed_73021`, `flat_feature_ablation`).
The observer-ablation cell remains atlas-ineligible by frozen design even though it classifies as a candidate.

## Coupled family-block permutation null correction

The as-executed package contains `controls.coupled_family_block_permutation_B1000_seed_73021.empirical_p_value = 0.13786213786213786` (mean `0.3924844660960251`).
That value came from an implementation defect: the null permuted input and target rows together, which leaves the ridge fit unchanged up to floating-point noise.

The corrected implementation permutes whole `family_component_id` blocks of target rows while holding input rows fixed (six training blocks, three calibration blocks, B=1000, seed 73021).
On the same saved aggregate vectors:
- corrected coupled-null mean `0.5446662789424171`, std `0.056023176570780445`, p05 `0.46347909583571634`, p50 `0.541014704561342`
- corrected empirical `p = 0.001998001998001998`
- `g4_predictive_pass = true`, `g4_within_tolerance_pass = true`, `g4_coupled_family_permutation_pass = true`, `g4_confirmatory_pass = true`
- replayed G5 result is identical to the as-executed G5 result (`g5_corrected_equals_as_executed = true` on the M1 Max runtime).

The preserved as-executed package was not modified.
Corrected replay files are outside Git at `$NG_LAB_ROOT/reports/2026-12-26-inkling2-mini-g4-g5-v1/corrected_analysis/`:
- `inkling2_g4_result.corrected.json` SHA-256 `eb4ef1b07b6b7c1de1ac3c53e7ed6b74523501ae4324826415328dc0598b9cd6`
- `inkling2_g5_result.corrected.json` SHA-256 `6a3e4c03c0c4fee2bb495affbd9fb6a146267e5e1d3ed290f70e27d14fb942f6`
- `replay_report.json` SHA-256 `3d4a950774201eb8e2594242f5975924a27934729aed291305500393e10f81d9`

Because the fixed analyzer adds the new flags and corrects the coupled-null value, the fixed `--validate-package` replay rejects the as-executed package with `ValueError: Inkling2 G4 deterministic replay disagrees`; this is expected and is not a change to the model output or the primary result.

## Claim adjudication

Supported by this result:

- Under the frozen Inkling protocol, the visit-24-to-48 affine-ridge map beats all static controls and both permutation nulls at the nominal cell, and nine of nine frozen localization cells pass the predictive and cost gates.
- The model run is deterministic across repeated forwards (`max_absolute_difference = 0.0`) and used the frozen formal-v1 metric basis (`234` records with `metric_names = [PSE_v1, Spearman_fidelity, LGD_v1, neighbor_edge_recall]`, `local_radius = 1.0`, finite positive `scale_fit`, zero `LGD == PSE` rows).
- The four sealed `letters` replication groups remain sealed (`replication_opened = false`), and no raw prompt, hidden-state, logit, or weight payload is persisted.

Not established:

- Fresh-prompt generalization, replication, scaling, allometry, a causal mechanism, a resonance episode, measured operational savings, atlas admission, operational readiness, or product promotion.
- Any retry: the one-shot is consumed (`retry_under_same_protocol_authorized = false`).
- Any claim about Inkling behavior outside the 26 opened G4 v0.4 prompt groups and the nine frozen cells.
- The structured subgroup nominal macro error `0.524003` exceeds `0.50`; per-group heterogeneity remains real (`clock_hours_v0` `0.604078` and `months_offset_addition_multitemplate_answered_v0` `0.598612` miss tolerance while four groups pass).

## Validation boundary

Routine software validation (no model access):

```sh
uv run pytest tests/test_inkling2_observer.py tests/test_inkling2_experiment_contract.py \
  tests/test_inkling2_experiment_runner.py tests/test_inkling2_experiment_analysis.py -q
uv run pytest -q
```

Package replay with the fixed runner (on a package produced by the fixed code):

```sh
uv run python -m neural_geometry.inkling2_experiment_runner \
  --repo-root . \
  --protocol protocols/measurement_contracts/neural_geometry_inkling2_mini_execution_protocol_v1.json \
  --validate-package /outside-git/inkling2-experiment-v1/package
```

The as-executed package and receipts live only on the M1 Max outside Git at `~/neural-geometry-lab/runs/2026-12-26-inkling2-mini-g4-g5-v1/`; copies of the aggregate files are at `$NG_LAB_ROOT/reports/2026-12-26-inkling2-mini-g4-g5-v1/` on the M5 Max.
