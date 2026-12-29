# Inkling-2-Mini scientific gate and method alignment reassessment

Date: 2026-12-28
Status: `REASSESSMENT_COMPLETE_NO_GATE_CHANGED_NO_RETRY`
Evidence class: `CONTRACT_VERSUS_CODE_AUDIT_NOT_NEW_MODEL_EVIDENCE`
Claim ceiling: unchanged (`E2` for the Inkling G4/G5 exact-roster result, `E1` for all captures; no upgrade)

Related records:
- [`inkling2-mini-g4-g5-v2-result-review-2026-12-26.md`](inkling2-mini-g4-g5-v2-result-review-2026-12-26.md)
- [`inkling2-neuron-head-tap-capture-v3-result-review-2026-12-28.md`](inkling2-neuron-head-tap-capture-v3-result-review-2026-12-28.md)
- [`../plans/inkling2-per-token-v4-and-ofs-streaming-plan-2026-12-28.md`](../plans/inkling2-per-token-v4-and-ofs-streaming-plan-2026-12-28.md)

## 1. Executive findings

| ID | Severity | Finding | Primary evidence | Disposition |
| --- | --- | --- | --- | --- |
| F1 | **High** | The Inkling vector is called `formal_v1_metrics`, but only 2 of its 4 components (`PSE_v1`, `LGD_v1`) are metrics defined by `protocols/metric_contracts/sno_formal_metrics_v1.json`. `Spearman_fidelity` and `neighbor_edge_recall` are not formal-contract metrics, and `PS_v1`, `SO_v1`, `LGDisc_v1` are not in the vector. | `inkling2_observer.FORMAL_V1_METRIC_NAMES`; `sno_formal_metrics_v1.json` `metrics` keys; `cyclic_sno_metric_bridge.build_full_rank_formal_v1_target_vector` | Do not change frozen v2/v3 artifacts. Correct the terminology in the paper and future contracts: name it the Inkling four-observable vector. |
| F2 | **High** | The Inkling vector fits its distance scale on the same expected/observed evaluation pairs (`least_squares dot(expected, observed) / dot(observed, observed)` per prompt set and state), while the formal metrics contract requires `evaluation_support_scale_fitting: forbidden` and zero calibration/evaluation pair overlap. | `neural_geometry_inkling2_mini_experiment_set_v1.json` `formal_v1_metrics.scale_fit_rule`; `inkling2_observer.formal_v1_vector_from_unit_states` lines 478-489; `sno_formal_metrics_v1.json` `scale_policy` | Do not change consumed results. State the scale-fit difference explicitly in the paper; in any successor experiment contract either use disjoint calibration support or name the in-sample estimator separately. |
| F3 | **Medium-High** | The experiment-set contract declares `require_structured_subgroup_beats_all_controls: true`, but the G4 analysis does not compare the structured subgroup against controls. In the v2 result the structured subgroup macro error is `0.524003 > 0.50` while the control subgroup is `0.260966`; `confirmatory_pass` is still `true` because the overall gate passes (`0.392484`, `4/6` groups, p-values). | `neural_geometry_inkling2_mini_experiment_set_v1.json` `analysis_gates.g4_style_map_fit`; `inkling2_experiment_analysis.analyze_inkling_g4`; preserved v2 `inkling2_g4_result.json` | Keep the v2 record as a nominal pass with a disclosed structured-subgroup failure. A successor experiment contract must either enforce a structured-subgroup gate or remove the field. |
| F4 | **Medium** | The G5 `pocket_candidate_rule` string requires `direct_replay_error<=1e-4`, but no `direct_replay_error` is computed or checked anywhere in the Inkling runner/analysis, and no v2 G5 cell record contains it. | `neural_geometry_inkling2_mini_experiment_set_v1.json` `analysis_gates.g5_style_localization.pocket_candidate_rule`; `inkling2_experiment_analysis.evaluate_inkling_g5_cells`; preserved v2 `inkling2_g5_result.json` | Define and implement the quantity in a successor protocol, or remove it from the rule text. Do not retroactively alter the v2 record. |
| F5 | **Medium** | The v3 neuron/head capture is outside any scientific gate. It observes 2 long-context groups × 8 prompts at 48 visits and persists descriptive aggregates; it cannot enter the 26-group G4/G5 analysis (14 train / 6 calibration / 6 primary) and has no pre-declared hypothesis, comparator threshold, or gate. | v3 protocol `neural_geometry_inkling2_module_tap_capture_protocol_v3.json`; v3 run package `inkling2-module-tap-capture-21f3d493-1bb7-4f99-9640-10892fe66053` | Retain E1 descriptive status. The v4 protocol (plan above) must pre-declare its question, stratified rows, and candidate gate before any one-shot. |
| F6 | **Medium** | The attention-row equivalence check uses an absolute tolerance of `0.01` on the weighted value sum. In the v3 one-shot `24/2,304` head-visits abstained, all on sliding-window visits (`0.0104–0.0309` max absolute difference); every full-attention visit passed. | `inkling2_module_tap_capture_v3.ATTENTION_ROW_EQUIVALENCE_ATOL`; v3 package `attention_rows.per_visit` | Preserve the frozen v3 observables and abstentions; do not change the tolerance post hoc. In v4, pre-declare a tolerance rationale (relative or float16-aware) before execution. |
| F7 | **Pass** | Core identities and 16 numeric gate constants match between code and contracts. | Audit output in §5 | Verified. |

## 2. What is aligned (verified)

1. **Model identity.** `inkling2_observer.FROZEN_MODEL_FILES` equals the `model_binding.file_digests` in the experiment-set contract, the v2 execution protocol, and the v3 module-tap protocol: 15 files, `16,873,811,514` bytes. The real M1 Max checkpoint was digest-verified during the v3 one-shot (`digests_verified: true`, `file_count: 15`).
2. **Observer frame identity.** `inkling2_observer.OBSERVER_FRAME_ID`, the experiment-set contract, and the v3 protocol all use `inkling2_loop_oq4e_partial_block_sum_final_nonpadding_token`.
3. **Gate constants.** All 16 audited constants agree between implementation and frozen contracts:
   - `MACRO_ERROR_TOLERANCE = 0.5`
   - `MINIMUM_GROUPS_WITHIN_TOLERANCE = 4`
   - `CLAIM_BEARING_GROUP_COUNT = 6`
   - `STRUCTURED_PRIMARY_GROUP_COUNT = 3`
   - `CONTROL_PRIMARY_GROUP_COUNT = 3`
   - `PENALTY_GRID = [0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0]`
   - `PERMUTATION_DRAWS = 1000`, `PERMUTATION_SEED = 73021`, `PERMUTATION_ALPHA = 0.05`
   - `MAX_CONDITION_NUMBER = 10000.0`, `MIN_FEATURE_STD = 1e-9`, `MAX_ABS_CORRELATION = 0.999999`
   - `MIN_PRIMARY_STRUCTURED_FRACTION = 0.5`
   - `FLAT_FEATURE_NAMES = [mean_norm, std_norm, eff_rank, centroid_cos]`
   - `ACTIVE_PARAMETER_COUNT = 3400000000`, `QUERY_COUNT = 60`
4. **Prompt roster.** The experiment-set contract and code both require 26 opened groups (`14` `shortcut_training`, `6` `shortcut_calibration`, `6` `primary_evaluation`; 3 structured + 3 shuffled-label controls) and 4 sealed `letters` replication groups. The six primary groups are:
   - `g4_v04__clock_hours_v0` (structured, RMSE `0.604078`)
   - `g4_v04__mod10_residues_v0` (structured, RMSE `0.369318`)
   - `g4_v04__months_offset_addition_multitemplate_answered_v0` (structured, RMSE `0.598612`)
   - `g4_v04__clock_hours_shuffled_labels_v0` (control, RMSE `0.143668`)
   - `g4_v04__mod10_residues_shuffled_labels_v0` (control, RMSE `0.367188`)
   - `g4_v04__months_offset_addition_multitemplate_answered_shuffled_labels_v0` (control, RMSE `0.272042`)
5. **Determinism.** Repeated-forward maximum absolute difference was `0.0` for the G4/G5 visits `[8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48]` and `0.0` across all 385 tap-visits in v3.
6. **Authorization and seals.** All authorization flags are false in the v1/v2/v3 and experiment protocols; the sealed `letters` groups remain unopened; consumed one-shots are recorded as no-retry.
7. **v1 coupled-null defect.** The v1 coupled-family permutation permuted input and target rows together (a no-op up to floating-point noise; `p = 0.137862`), corrected to whole-family target-block permutation in v2 (`p = 0.001998`). This is already documented in the v2 review and protocol `supersedes_protocol`.

## 3. Detailed findings

### F1 — Metric-basis naming and coverage (High)

- What the code measures: `inkling2_observer.FORMAL_V1_METRIC_NAMES = ("PSE_v1", "Spearman_fidelity", "LGD_v1", "neighbor_edge_recall")`, assembled by `cyclic_sno_metric_bridge.build_full_rank_formal_v1_target_vector`.
- What `protocols/metric_contracts/sno_formal_metrics_v1.json` defines: `PSE_v1`, `PS_v1`, `SO_v1`, `LGD_v1`, `LGDisc_v1`.
  - In the 4-vector: `PSE_v1` and `LGD_v1` are formal-contract metrics.
  - Not in the formal contract: `Spearman_fidelity` (the same Spearman term appears only as `metric_fidelity` inside `SO_v1`) and `neighbor_edge_recall` (top-`neighbor_count` neighbor recall).
  - Not in the vector: `PS_v1`, `SO_v1`, `LGDisc_v1`.
- Why it matters: the paper and protocol labels `formal_v1_metrics` could be read as claiming the complete formal-v1 metric suite. That stronger reading is not supported.
- Recommended action: call the Inkling vector the **Inkling four-observable vector** and list its exact relationship to the formal-v1 contract. Do not rename the frozen JSON fields retroactively; document the mapping in the paper and in any successor contract.

### F2 — Scale-fit policy conflict (High)

- `inkling2_observer.formal_v1_vector_from_unit_states` computes:
  `scale_fit = dot(expected, observed) / dot(observed, observed)` over the 28 evaluation pairs of the prompt set, then passes that `scale_fit` to `formal_projection_shadow` and `formal_local_geodesic_distortion` (`PSE_v1`, `LGD_v1`).
- `sno_formal_metrics_v1.json` `scale_policy` states:
  - `evaluation_support_scale_fitting: "forbidden"`
  - `calibration_evaluation_pair_overlap: "must_equal_zero"`
  - `disjoint_calibration_estimator: "sum(d_M*d_F)/sum(d_F^2)"`
- The Inkling experiment contract explicitly predeclares the in-sample rule (`least_squares dot(expected, observed) / dot(observed, observed) per prompt set and state`), so this was not hidden drift — but it is a different estimator from the formal metrics contract. `PSE_v1` and `LGD_v1` values are therefore not produced under the formal contract's scale policy.
- Recommended action: in the paper, state that the Inkling PSE/LGD use the experiment-specific in-sample least-squares scale, not the disjoint calibration scale of `sno_formal_metrics_v1`. In any successor Inkling contract, either add a disjoint calibration support or give the two metrics explicit distinct names.

### F3 — Structured-subgroup gate vs implementation (Medium-High)

- Contract: `analysis_gates.g4_style_map_fit.require_structured_subgroup_beats_all_controls: true` and `mandatory_subgroup_reporting` includes `structured_primary_subgroup_macro_nrmse` and `control_primary_subgroup_macro_nrmse`.
- Contract loader: `inkling2_experiment_contract.py` line ~314 validates the field is `true`.
- Analysis: `inkling2_experiment_analysis.analyze_inkling_g4` computes `structured_subgroup_macro_error` and `control_subgroup_macro_error` and reports them, but `predictive_pass` and `confirmatory_pass` do not use them. The only controls compared are on the overall primary macro error.
- Observed v2 values: overall candidate macro error `0.392484`; among the six primary groups `4/6` are within `0.50`; structured subgroup macro error `0.524003` (> `0.50`); control subgroup `0.260966`. `confirmatory_pass = true`.
- Recommended action: keep the v2 disclosure exactly as recorded. For a future Inkling experiment contract (new version, fresh one-shot), either enforce the structured-subgroup gate in code or remove `require_structured_subgroup_beats_all_controls` from the contract text; never silently reinterpret the existing field.

### F4 — `direct_replay_error` is declared but not computed (Medium)

- Contract text (`g5_style_localization.pocket_candidate_rule`): `predictive_gate = direct_replay_error<=1e-4 AND candidate_macro_error<=0.5 AND groups_within_tolerance>=4 of 6 AND candidate_beats_all_controls`.
- Code: `evaluate_inkling_g5_cells` computes `predictive = candidate_macro <= 0.50 and within >= 4 and better_than_all_controls`; it has no direct-replay term. `direct_replay_error` does not appear in `inkling2_experiment_runner.py`, `inkling2_experiment_analysis.py`, or the preserved v2 G5 result.
- Recommended action: a successor protocol must either define and implement a direct-replay fidelity check with the `1e-4` threshold, or drop that clause. The v2 G5 result (9/9 `candidate_fixed_map_neighbor`) cannot be retroactively re-adjudicated.

### F5 — Neuron/head capture is outside the scientific gates (Medium)

- G4/G5 are defined over 26 opened groups with fixed roles (`14` train, `6` calibration, `6` primary) and visits `[8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48]`, mapping visit 24 to visit 48 through a 4-component affine-ridge fit.
- Capture v3 observes the long-context prompt family only: 2 groups × 8 prompts, all 48 visits + readout, and aggregate head/expert/attention-row/neuron statistics at the final token. It is a separate, descriptive observer increment and cannot be evaluated by `analyze_inkling_g4` or `evaluate_inkling_g5_cells` (which require 26 groups with the fixed roles).
- The v3 protocol therefore correctly declares `scientific_claim_ready: false`, `evidence_stage: E1`, and no gate. The alignment action is to define the deeper measurements' questions, comparators, and thresholds in the v4 protocol before execution, or keep them explicitly descriptive.

### F6 — Attention-row equivalence tolerance and abstentions (Medium)

- v3 frozen configuration: `ATTENTION_ROW_EQUIVALENCE_ATOL = 0.01`, absolute difference between the recomputed weighted value sum and the captured attention output.
- Observed in the single authorized v3 run:
  - `2,280` of `2,304` head-visits measured; `24` abstained as `ABSTAIN_ATTENTION_ROW_EQUIVALENCE_FAILED`.
  - All 24 abstentions are on sliding-window visits; every full-attention visit passed.
  - Observed maximum absolute differences for abstained heads: `0.0104–0.0309`.
- This is a numerical equivalence gate, not a scientific gate; abstentions are preserved and never imputed. Do not change `0.01` for v3. For v4, predeclare the tolerance rationale and a float16/relative-accuracy criterion before the authorized run.

## 4. Measurement-to-method alignment map

| Layer | Object measured | Frame / roster | Gate or decision rule | Claim ceiling |
| --- | --- | --- | --- | --- |
| Formal metric implementation (`sno_formal_metrics_v1.json`) | PSE_v1, PS_v1, SO_v1, LGD_v1, LGDisc_v1 with disjoint calibration scale | declared frame; software semantics | contract validation only | none (`FORMAL_METRIC_IMPLEMENTATION_CONTRACT`) |
| Inkling experiment G4/G5 (execution protocol v2) | 4-observable vector at visits 8..48; visit 24 → visit 48 | final non-padding token; 26 opened groups (14/6/6) + 4 sealed `letters` groups | G4: macro ≤ 0.50, ≥4/6 groups, candidate < persistence/training mean/flat ablation, target-perm p ≤ 0.05, coupled-family p ≤ 0.05; G5: candidate macro ≤ 0.50, ≥4/6, beats 4 controls, cost gain > 0 | `E2` exact finite roster |
| Full-model capture v2 / Inkling Model Atlas v1–v4 | 49 visit states as formal-v1 vectors, 26 groups | final non-padding token | package validation and atlas admission rules; no new scientific gate | `E1` metadata/read model (no claim upgrade) |
| Module-tap capture v1/v2 | 3 state taps + MoE routing, 26 groups (v1) / 2 long-context groups (v2) | final non-padding token | determinism, package validation; descriptive diagnostics only | `E1` |
| Neuron/head capture v3 | state taps + MoE routing + `attention_heads`, `expert_contribution`, `attention_rows`, `mlp_neurons` | 2 long-context groups × 8 prompts; 48 visits + readout; final token | `--validate-protocol`, authorization-first refusal, determinism 0.0, package validation, attention-row equivalence 0.01; no scientific hypothesis gate | `E1` descriptive only |
| InvariantOS / InvariantComputer M4 OFS bundle | compact capture summary + canonical manifest SHA-256 | static metadata | fail-closed Go/Swift verifier, unknown fields rejected, ≤1 MiB, forbidden markers | `NO_AUTHORITY`; not model evidence |

## 5. Audit evidence (commands and outputs)

Command executed (from the repository root with `PYTHONPATH=src .venv/bin/python`): an in-memory audit loading `inkling2_observer`, `inkling2_experiment_analysis`, the experiment-set contract, execution protocol v2, module-tap protocol v3, `sno_formal_metrics_v1.json`, and the preserved v2 package under
`$NG_LAB_ROOT/reports/2026-12-26-inkling2-mini-g4-g5-v2/package`. Exact key outputs:

- `observer.OBSERVER_FRAME_ID`: `inkling2_loop_oq4e_partial_block_sum_final_nonpadding_token` (identical in experiment-set contract and protocol v3)
- `FORMAL_V1_METRIC_NAMES`: `('PSE_v1', 'Spearman_fidelity', 'LGD_v1', 'neighbor_edge_recall')`
- `not in formal contract`: `['Spearman_fidelity', 'neighbor_edge_recall']`
- `formal contract not in vector`: `['LGDisc_v1', 'PS_v1', 'SO_v1']`
- `scale_fit_rule`: `least_squares dot(expected, observed) / dot(observed, observed) per prompt set and state`
- `formal contract evaluation_support_scale_fitting`: `forbidden`
- `require_structured_subgroup_beats_all_controls in analysis code`: `False`
- `direct_replay_error in analysis code`: `False`; in runner: `False`
- `observer digests == experiment_set digests`: `True`
- `observer digests == protocol_v2 digests`: `True`
- `observer digests == protocol_v3 digests`: `True`
- `observer digest names`: the 15 frozen files including the eight safetensors/JSON groups and `mtp.safetensors`
- All 16 audited gate constants: `match=True`
- Preserved v2 G4: `candidate macro_error: 0.39248446609602466`; `structured_subgroup_macro_error: 0.5240028102154874`; `control_subgroup_macro_error: 0.26096612197656177`; `groups_within_tolerance: 4`; `required_groups_within_tolerance: 4`; `tolerance: 0.5`; `predictive_pass: True`; `coupled_family_permutation_pass: True`; `within_tolerance_pass: True`; `confirmatory_pass: True`; target permutation `p = 0.000999000999000999`; coupled family-block permutation `p = 0.001998001998001998`
- Preserved v2 G4 controls: `flat_feature_ablation = 0.5228897802656717`; `inkling2_training_mean = 0.5394752046975088`; `same_cell_source_persistence = 0.6205694835798851`
- Primary group mapping (group → RMSE, negative control):
  - `g4_v04__clock_hours_v0` → `0.604078` (structured)
  - `g4_v04__mod10_residues_v0` → `0.369318` (structured)
  - `g4_v04__months_offset_addition_multitemplate_answered_v0` → `0.598612` (structured)
  - `g4_v04__clock_hours_shuffled_labels_v0` → `0.143668` (control)
  - `g4_v04__mod10_residues_shuffled_labels_v0` → `0.367188` (control)
  - `g4_v04__months_offset_addition_multitemplate_answered_shuffled_labels_v0` → `0.272042` (control)
- Preserved v2 G5: `classification_counts = {"candidate_fixed_map_neighbor": 9}`; `cell_count = 9`; `scientific_candidate_found: True`; any `direct_replay_error` present in cell results: `False`

## 6. Recommended corrective sequence

1. **No retroactive change.** Do not edit the v1/v2/v3 protocols, packages, or result reviews. Both Inkling experiment one-shots and the v3 capture one-shot are consumed and no retry is permitted.
2. **Paper/terminology.** Use "Inkling four-observable vector" for `[PSE_v1, Spearman_fidelity, LGD_v1, neighbor_edge_recall]`; state that only `PSE_v1` and `LGD_v1` are defined in `sno_formal_metrics_v1.json`, that `Spearman` is a factor of `SO_v1` there, and that `PS_v1`, `SO_v1`, `LGDisc_v1` are not computed. State the in-sample scale fit rule explicitly.
3. **Successor Inkling experiment contract (if any).** Add an explicit structured-subgroup gate or remove the unenforced field; define and implement `direct_replay_error` or remove the clause; decide on disjoint calibration scale support; all authorization flags false; new one-shot flag and reserved run ID.
4. **v4 capture protocol.** Keep E1 descriptive unless a pre-declared question and gate are added; freeze the 11 position strata, the equivalence tolerance rationale, and the gate configuration before any one-shot.
5. **System integration.** The M4 OFS scientific bundle (`invariantcomputer` `2f51ed6`) is a real artifact of this capture; OFS Core attestation support for M3/M4 remains the bounded item in the v4 plan.

## 7. Claim boundary

This reassessment changes no frozen contract, code behavior, gate value, or recorded result. It establishes no new model evidence and upgrades no claim. Its findings are internal-consistency and method-alignment findings that must be reflected in the paper and in any future (newly versioned) protocol.
