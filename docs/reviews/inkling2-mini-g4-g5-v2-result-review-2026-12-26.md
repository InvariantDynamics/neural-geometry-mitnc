# Inkling-2-Mini formal-v1 G4/G5 v2 one-shot result review

Date: 2026-12-26
Disposition: `INKLING2_MINI_G4_G5_V2_ONE_SHOT_CONFIRMATORY_PASS_NINE_OF_NINE_LOCALIZATION_CELLS`
Retry disposition: `NO_RETRY`

## Executive conclusion

The owner-authorized Inkling-2-Mini v2 one-shot ran once on the M1 Max and published a valid, self-consistent aggregate-only package (`inkling2-experiment-041b3531-31e3-49d5-b4bc-2ce80da84916`). The deterministic replay verifier accepts this package exactly (`valid: true`, exit status `0`), because the stored analysis was produced by the corrected implementation from the start.

The result matches the preserved v1 run and its corrected replay exactly:

- **Nominal G4-style formal-v1 test (visit 24 final token -> visit 48 final readout): PASS.** Primary macro error `0.392484 <= 0.50`; `4/6` groups within `0.50` (required `4`); candidate beats persistence (`0.620569`), training mean (`0.539475`), and flat-feature ablation (`0.522890`); target-permutation null `p = 0.000999`; coupled family-block permutation null `p = 0.001998`. `g4_predictive_pass = true`, `g4_within_tolerance_pass = true`, `g4_coupled_family_permutation_pass = true`, `g4_confirmatory_pass = true`.
- **G5-style localization: 9/9 cells classified `candidate_fixed_map_neighbor`** with candidate macro errors `0.310957` to `0.412233`, `4/6` to `6/6` groups within `0.50`, and positive cost gain in every cell (`0.0611` to `0.7543`). The penultimate-token observer-ablation cell classifies as a candidate but remains `atlas_scope_expansion_eligible = false` by frozen design.

The v2 package's `inkling2_group_metric_vectors.jsonl`, `inkling2_g4_result.json`, and `inkling2_g5_result.json` are byte-identical to the v1 corrected replay
(`f9407421...`, `eb4ef1b0...`, `6a3e4c03...`).

This is an exact finite-roster E2 result over the 26 opened G4 v0.4 prompt groups and nine frozen cells. It does not establish fresh-prompt generalization, replication (the four `letters` groups remain sealed), scaling, allometry, mechanism, resonance, measured operational savings, atlas admission, or product readiness. Both v1 and v2 one-shots are consumed and retry is forbidden.

## Exact source binding

| Field | Frozen value |
| --- | --- |
| One-shot run ID | `pythia410m-inkling2-mini-localization-20261226-v2` |
| Package ID | `inkling2-experiment-041b3531-31e3-49d5-b4bc-2ce80da84916` |
| Execution protocol canonical SHA-256 | `ed52c58e12aedf31c23abb97ca111acf60d41c38ffe20b50a905d36c09b47954` |
| Execution protocol file SHA-256 | `55d9e49d88ce74972da21610b50423e1fa3b14234de4d4910400e2bc5d0ba150` |
| Superseded v1 protocol canonical SHA-256 | `8b5b13bad11384c00a89743797e0a58bfd18a865ccebcf62bb21330d598f8691` |
| Experiment-set contract canonical SHA-256 | `9ecfbbdb6a01890293147512cc2090812b8e3d6c4ba97499a141889bb0c16e0f` |
| Attempt receipt SHA-256 | `25ab79fbe03f6050aa41ad268fe159aa0f4bd58003780f079e7cb3cd657b8123` |
| Run log SHA-256 | `0449b1eb34b9f79e7ce0ee1b1e1cb226ffab1562ed86b93a2601fc589539968b` |
| Model | `Inkling-2-Mini-oQ4e-mtp`, 15 checkpoint files, `16,873,811,514` bytes, all digests verified before load |
| Host / runtime | `local-m1max-host`, Apple M1 Max, 32 GiB, macOS 26.2; Python `3.11.18`, oMLX `0.8.9`, MLX `0.32.5`, mlx-lm `0.32.3.dev8+g0d4d3d04f`, mlx-vlm `0.8.1`, transformers `5.25.1`, numpy `2.3.5` |
| Attempt window | `2026-12-26T19:10:21.835805Z` start; generation `104.087 s`, model load `4.215 s`, analysis `0.395 s`; 741 prompts, 12,771 active tokens |
| Repeated-forward determinism | `max_absolute_difference = 0.0` across visits `[8,12,16,20,24,28,32,36,40,44,48]` |

Package files (outside Git at `~/neural-geometry-lab/runs/2026-12-26-inkling2-mini-g4-g5-v2/package` on the M1 Max):

| Package file | SHA-256 |
| --- | --- |
| `inkling2_plan.json` | `8fa4fe435efc3951020c6896edaebd24dd1d4d0bf579c4d6aa20372647ed442e` |
| `inkling2_group_metric_vectors.jsonl` | `f94074211daf2b27303c8fc072075b692fb48e13bdfbea7e4ac43aff678375c5` |
| `inkling2_g4_result.json` | `eb4ef1b07b6b7c1de1ac3c53e7ed6b74523501ae4324826415328dc0598b9cd6` |
| `inkling2_g5_result.json` | `6a3e4c03c0c4fee2bb495affbd9fb6a146267e5e1d3ed290f70e27d14fb942f6` |
| `inkling2_summary.json` | `832f1d76e68787011bf71bc2fc204ef5330e2b609a3034c9e7a5bcb64a4abe4d` |
| `inkling2_manifest.json` | `7d72b60e123e942edab9c62ef36e0bb29cfca846a74854d0542f8b4c853068ca` |

## Why v2 exists

The v1 protocol (`pythia410m-inkling2-mini-localization-20261226-v1`, package `inkling2-experiment-a490c9cb-62cb-4030-b93c-234652f97053`) was executed once with the fixed model/observer code, but its analysis code contained a defect in `coupled_family_block_permutation_null`: it permuted input and target rows together, so the null was a no-op up to floating point noise (`empirical_p_value = 0.137862`). The preserved v1 package is not modified. The corrected implementation permutes whole `family_component_id` target blocks while holding input rows fixed (`empirical_p_value = 0.001998`), and the v2 protocol supersedes v1 so that a fresh one-shot package contains the corrected analysis from the start. The v2 deterministic replay verifier accepts the v2 package with exit status `0`.

## Per-cell result

`classification_counts = {"candidate_fixed_map_neighbor": 9}`; `scientific_candidate_found = true`.

| Cell | Candidate macro err | Within 0.50 | Cost gain | Classification |
| --- | ---: | ---: | ---: | --- |
| `fixed-gap-24__visit08-to32` | 0.355948 | 6/6 | 0.4666 | `candidate_fixed_map_neighbor` |
| `fixed-gap-24__visit12-to36` | 0.379806 | 5/6 | 0.4666 | `candidate_fixed_map_neighbor` |
| `fixed-gap-24__visit16-to40` | 0.356038 | 6/6 | 0.4666 | `candidate_fixed_map_neighbor` |
| `fixed-gap-24__visit20-to44` | 0.310957 | 6/6 | 0.4666 | `candidate_fixed_map_neighbor` |
| `fixed-target-48__visit16-to48` | 0.315535 | 6/6 | 0.7543 | `candidate_fixed_map_neighbor` |
| `fixed-target-48__visit20-to48` | 0.340804 | 6/6 | 0.6207 | `candidate_fixed_map_neighbor` |
| `fixed-target-48__visit28-to48` | 0.341955 | 6/6 | 0.2843 | `candidate_fixed_map_neighbor` |
| `fixed-target-48__visit32-to48` | 0.353504 | 5/6 | 0.0611 | `candidate_fixed_map_neighbor` |
| `observer-ablation__visit24-penultimate-to48-final` | 0.412233 | 4/6 | 0.4666 | `candidate_fixed_map_neighbor` (atlas-ineligible) |

## Claim adjudication

Supported: under the frozen Inkling v2 protocol, the formal-v1 visit-24-to-48 affine-ridge map passes the nominal confirmatory gate and all nine frozen localization cells pass the candidate rule. The model run is deterministic across repeated forwards, uses the formal-v1 metric basis, leaves the four sealed `letters` replication groups sealed, and persists no prompt text, hidden states, logits, or weights.

Not established: fresh-prompt generalization, replication, scaling, allometry, a causal mechanism, a resonance episode, measured operational savings, atlas admission, operational readiness, product promotion, or any claim outside the 26 opened groups and nine frozen cells. The nominal structured-subgroup macro error is `0.524003 > 0.50`, and `clock_hours_v0` (`0.604078`) and `months_offset_addition_multitemplate_answered_v0` (`0.598612`) fail the per-group tolerance.

## Validation boundary

The v2 package was replay-validated on the M1 Max (no model access):

```sh
cd ~/neural-geometry-lab/code/neural-geometry
PYTHONPATH=src /opt/homebrew/Cellar/omlx/0.8.9/libexec/bin/python3.11 \
  -m neural_geometry.inkling2_experiment_runner \
  --repo-root . \
  --protocol protocols/measurement_contracts/neural_geometry_inkling2_mini_execution_protocol_v2.json \
  --validate-package ~/neural-geometry-lab/runs/2026-12-26-inkling2-mini-g4-g5-v2/package
```

It returned exit status `0` with `valid: true`, `package_id = inkling2-experiment-041b3531-31e3-49d5-b4bc-2ce80da84916`, `group_count = 26`, `cell_count = 9`, `candidate_final_token_cell_count = 9`, `g4_predictive_pass = true`, `g4_primary_macro_error = 0.39248446609602466`, `replication_opened = false`.

The v1 package and its corrected replay remain preserved alongside it; the earlier review is `docs/reviews/inkling2-mini-g4-g5-result-review-2026-12-26.md`. Routine tests never access the model or MLX.
