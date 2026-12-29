# Inkling-2-Mini experiment set for the formal-v1 observer-frame line

Date: 2026-12-26
Status: `CONTRACT_READY_EXECUTION_NOT_AUTHORIZED`
Contract: `protocols/measurement_contracts/neural_geometry_inkling2_mini_experiment_set_v1.json`

## Goal

Adapt the formal-v1 G4/G5 observer-frame experiment set from Pythia-410M to the already-installed
`Inkling-2-Mini-oQ4e-mtp` checkpoint served by oMLX 0.8.9 on the M1 Max, starting with a
payload-free contract, a guarded hidden-state observer adapter, and a real-model observer probe
that confirms hidden-state capture and formal-v1 metric extraction.

## Boundary

The frozen model, runtime, and observer frame are:

- **Model:** `Inkling-2-Mini-oQ4e-mtp` (base `thinkingmachines/Inkling-2-Mini`), architecture
  `Inkling2LoopForConditionalGeneration`, `model_type = inkling2_loop`, oQ4e mixed-precision MLX
  quantization (26.389B total / 3.4B active parameters; 4.915 bits/weight for LM+vision,
  5.047 including the DSpark draft).
- **Architecture:** `hidden_size = 2304`, `num_hidden_layers = 24`,
  `vocab_size = 201024` (`unpadded_vocab_size = 200058`), 24 attention heads / 8 KV heads,
  `head_dim = 128`, `sliding_window_size = 1024`, `rel_extent = 1024`,
  `n_layers_per_attn_res_block = 6`, loop core `6..18` with `num_passes = 3` and
  `is_varloop = false`. That gives `6 + 12*3 + 6 = 48` layer visits plus the final-norm readout.
- **Host and runtime:** local Apple M1 Max host, Apple M1 Max, 32 GiB
  unified memory, macOS 26.2; Python 3.11.18, oMLX 0.8.9, MLX 0.32.5, mlx-lm 0.32.3.dev8,
  mlx-vlm 0.8.1, transformers 5.25.1, numpy 2.3.5, tokenizers 0.23.3, safetensors 0.8.0.
- **Checkpoint location:** outside Git at `$OMLX_MODELS_DIR/Inkling-2-Mini-oQ4e-mtp`.
  All 15 checkpoint files are frozen by size and SHA-256 in the contract and in
  `src/neural_geometry/inkling2_observer.py`.
- **Observer frame:** `omlx.patches.inkling2.vlm.load` -> `Model.forward(inputs, cache=None,
  input_embeddings=None, return_hidden=True, capture_layer_ids=<visits>)`. Captured states at
  visits `0..47` are the **partial block sum entering that layer visit**; index `48` is the
  final-norm readout. Text-only inputs, no image tokens, batch size 1, no padding, final
  non-padding token. Visits `18` and `30` capture the identical prelude state as visit `6`, so the
  cell grid avoids them as source visits.
- **Metric basis:** formal-v1 `[PSE_v1, Spearman_fidelity, LGD_v1, neighbor_edge_recall]` via
  `cyclic_sno_metric_bridge.build_full_rank_formal_v1_target_vector`, per-prompt-set least-squares
  `scale_fit = dot(expected, observed) / dot(observed, observed)`, `local_radius = 1.0`, expected
  graph distances over structure units, neighbor mask at graph distance `1`.
- **Prompt roster:** the G4 v0.4 opened roster (26 groups: 14 training, 6 calibration, 6 primary;
  opened assignments SHA-256 `f58063cb…`), with the four `letters`-family replication groups
  sealed (`replication_opened = false`).
- **Cells:** the Pythia-410M G5 grid doubled from 24 layers to 48 visits:
  - fixed gap 24 final-token cells: `8->32`, `12->36`, `16->40`, `20->44`;
  - fixed target 48 final-token cells: `16->48`, `20->48`, `28->48`, `32->48`;
  - observer ablation: visit `24` penultimate token -> visit `48` final token.

## Non-goals

- Loading model weights or executing a scientific run from routine validation.
- Establishing cross-model transfer, fresh-prompt generalization, replication, scaling, allometry,
  mechanism, a resonance episode, measured operational savings, atlas admission, or product
  readiness.
- Opening the four sealed `letters`-family replication groups.
- Adding or changing any `systems-resonance` v0.6 G5 protocol behavior; the Inkling experiment will
  require its own versioned consumer binding when a run is authorized.

## Assumptions

- The oMLX 0.8.9 Inkling2 patch is the authoritative MLX implementation for this checkpoint and is
  bound by the eight file SHA-256 values in the contract (`__init__.py`, `model.py`, `loader.py`,
  `vlm.py`, `kernels.py`, `processing.py`, `cache.py`, `oq_layout.py`).
- `Model.forward` accepts no padding attention mask, and `cache=None` leaves `KVCache.left_padding`
  unset, so every forward uses batch size 1 with no padding.
- The `capture` dictionary in `Inkling2TextModel.__call__` is the intended feature-tap interface:
  `capture[visit] = h` before the layer call and `capture[num_visits] = out` for the final readout.
- Measured on the M1 Max on 2026-12-26: model load `3.8 s`, active memory about `15.5 GB`,
  warm forwards deterministic across repeated runs; a 4-prompt batch of 22 tokens took
  `0.39-0.44 s` warm.

## Evidence class

`PAYLOAD_FREE_PREEXECUTION_CROSS_MODEL_OBSERVER_CONTRACT` for the committed contract, validator,
and tests. The real-model probe is harness/observer calibration evidence only; it is not a G4/G5
scientific result and does not establish a claim.

## Validation path

```sh
uv run pytest tests/test_inkling2_observer.py tests/test_inkling2_experiment_contract.py -q
uv run python -m neural_geometry.inkling2_experiment_contract \
  --contract protocols/measurement_contracts/neural_geometry_inkling2_mini_experiment_set_v1.json
uv run pytest tests/test_project_governance.py tests/test_validate_stage.py -q
uv run ng-validate-project-governance --repo-root .
```

## Real-model probe (2026-12-26, M1 Max, metadata only)

A self-contained probe loaded the model through oMLX's MLX loader, validated the config, and ran
all 26 opened G4 v0.4 prompt groups (741 prompts) with batch size 1, capturing visits 24 and 48.
The model produced finite formal-v1 vectors for every group at both visits:

- total forward time `113.2 s`; load `3.81 s`; peak active MLX memory about `15.5 GB`;
- zero `LGD_v1 == PSE_v1` rows;
- visit-24 vector medians `[0.6794, 0.0161, 1.4630, 0.1833]`; visit-48 medians
  `[0.6279, 0.1083, 1.7211, 0.2500]`;
- `scale_fit` range `47.29..261.96` at visit 24 and `16.94..530.98` at visit 48.

The probe report is outside Git at
`$NG_LAB_ROOT/reports/2026-12-26-inkling2-mini-formal-v1-probe/probe_report.json`
(copied from the M1 Max). It contains aggregate metric vectors only, no prompt text, hidden
states, or logits.

## Risks and rollback

- The M1 Max has 32 GiB total; loading the 15.5 GB model via a separate process requires the
  oMLX server model to be unloaded first. The probe unloaded the oMLX model through its admin API
  and reloaded it afterwards; oMLX `/health` returned `loaded_count = 1` after each probe.
- MLX bfloat16 arrays cannot be converted directly by NumPy; the observer's `capture_visit_states`
  takes an explicit `state_converter` (`state.astype(mx.float32)` on MLX).
- oMLX upgrades change the patch file digests and require a new contract version.
- Rollback is deletion of the contract, observer module, contract validator, tests, and docs
  section together; no model state or protocol artifact was mutated.

## Execution protocol and guarded runner

The v1 execution protocol
(`protocols/measurement_contracts/neural_geometry_inkling2_mini_execution_protocol_v1.json`,
canonical SHA-256
`8b5b13bad11384c00a89743797e0a58bfd18a865ccebcf62bb21330d598f8691`) was
consumed once on 2026-12-26 by the owner-authorized one-shot
`pythia410m-inkling2-mini-localization-20261226-v1`, which published package
`inkling2-experiment-a490c9cb-62cb-4030-b93c-234652f97053` (nominal G4
formal-v1 macro error `0.392484` with `4/6` groups within `0.50`; `9/9` G5
cells `candidate_fixed_map_neighbor`). The as-executed package's stored G4
result contains a pre-fix coupled family-block permutation value (`0.137862`,
corrected replay `0.001998`) and cannot be replayed by the fixed verifier, so it
is preserved as-is and retry under v1 is forbidden.

The current protocol is
`protocols/measurement_contracts/neural_geometry_inkling2_mini_execution_protocol_v2.json`
(canonical SHA-256
`ed52c58e12aedf31c23abb97ca111acf60d41c38ffe20b50a905d36c09b47954`).
It binds the v1 consumed result as a predecessor, keeps the experiment-set
contract, the 26-group roster, the nine-cell grid, the formal-v1 metric basis,
the penalty/permutation/tolerance gates, and reserves the run ID
`pythia410m-inkling2-mini-localization-20261226-v2`. Its authorization block
remains all-false; the explicit
`--authorize-inkling2-experiment-one-shot-v2` CLI flag is the one-shot gate and
is checked before path resolution, protocol reads, model-directory access, model
load, or output creation.

`src/neural_geometry/inkling2_experiment_runner.py` implements the guarded
runner, the atomic six-file outside-Git package (`inkling2_plan.json`,
`inkling2_group_metric_vectors.jsonl`, `inkling2_g4_result.json`,
`inkling2_g5_result.json`, `inkling2_summary.json`, `inkling2_manifest.json`),
attempt/failure receipts outside the package, and deterministic replay
validation. `src/neural_geometry/inkling2_experiment_analysis.py` implements the
G4-style affine-ridge fit (14/6/6, unpenalized intercept, penalty grid
`1e-4..100`, train-only median/IQR normalizer, B=1000 target-permutation and
coupled family-block permutation nulls) and the G5-style nine-cell evaluation.

```sh
uv run pytest tests/test_inkling2_observer.py tests/test_inkling2_experiment_contract.py tests/test_inkling2_experiment_runner.py tests/test_inkling2_experiment_analysis.py tests/test_inkling2_result_review.py -q
```
