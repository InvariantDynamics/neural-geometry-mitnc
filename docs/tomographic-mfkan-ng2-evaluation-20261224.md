# Slice NG-2: Multi-Scale Pythia Z1→Z2 Tomographic Surrogate & Fail-Closed MFKAN Evaluation (2026-12-24)

> **NG-2d disposition (2026-12-25).** Under the preregistered pass-or-retire decision contract `protocols/measurement_contracts/tomographic_mfkan_ng2d_decision_v0.json` (gate `tomographic_mfkan_escalation_gate_v0` unchanged, no gate relaxation, no new inference, no rerun), the bound evidence (this document plus the sparsity ablation and the digest-pinned lab reports) rendered the disposition **`retired_from_tomographic_observer_line_pending_z3`**: all seven frozen variants fail the gate and the explicit BCE MLP baseline remains ahead on every grouped split. The MFKAN line is retired from the tomographic surrogate-observer escalation line pending a separate Z3-scale preregistration with authorized grouped support; its diagnostic-runner role and the DKM/Orion continuous-regression role are unchanged. Disposition receipt (outside Git): `reports/2026-12-24-ng2-bspline-mfkan-evaluation/ng2d_disposition_receipt.json` (SHA-256 `ddebf7d10d5963e99d9332461a3e8189f67f27841c4db09edb982bfc323e77ae`).

## Scope and Claim Boundary

- **Evidence stage:** `E1` diagnostic surrogate evaluation (`DIAGNOSTIC_TOMOGRAPHIC_MFKAN_COMPARISON`, `tomographic_mfkan_comparison_not_model_evidence`).
- **Gate verdict:** `hold_mfkan_as_diagnostic_runner` (`passed: false` under `tomographic_mfkan_escalation_gate_v0`).
- **Raw artifacts (strictly outside Git):** `$NG_LAB_ROOT/reports/2026-12-24-ng2-bspline-mfkan-evaluation/` (`tomographic_mfkan_comparison.json` SHA-256: `4529584b454210a68bf56f42c4595790e6489e0af86b477c98a1cf3e8ab8afb7`).
- **Non-claims:** Predicts observer-frame diagnostic scan outcomes (`passed_exploratory_gate`), not latent geometry truth, topology recovery, behavior alignment, or intervention validity.

## Experimental Design

1. **Models (5 offline cached Pythia scales):** `pythia70m`, `pythia160m`, `pythia410m`, `pythia1b`, `pythia1_4b` (`local_files_only=True`).
2. **Panels (12 default scan panels across 4 panel families):** 6 positive/probe panels (`weekdays_v0`, `months_v0`, `letters_multitemplate_v0`, `months_offset_addition_multitemplate_v0`, `months_offset_addition_multitemplate_answered_v0`, `months_offset_addition_multitemplate_choices_v0`) paired with 6 shuffled-label negative controls (`*_shuffled_labels_v0`).
3. **Resolutions (120 rows total):**
   - `Z1_COARSE_MORPHOLOGY` (`model_registry_default_layer_indices`): 60 rows (`21` exploratory passes, `39` fails).
   - `Z2_REGIONAL_TOMOLOGY` (`regional_dense_layer_indices`): 60 rows (`37` exploratory passes, `23` fails).
4. **Numerical repair validated during NG-2:**
   - Masked zero-variance training columns (`active_x_mask`), floored near-zero feature scale (`min_scale >= 5e-2`), added small-sample (`p > n`) hidden spline ridge scaling in `BSplineKAN`, and removed redundant 4× Fourier-polynomial pre-lifting ahead of B-spline basis expansion (`vectorize_kan`), eliminating out-of-sample spline/SiLU blowup on unseen fold one-hot categories while preserving exact analytical 1st/2nd derivatives.

## Results Summary

| Model / Baseline | Primary (`Z1 → Z2`) Acc | Primary Brier | Grouped LOMO (5 folds) Acc | Grouped LOFO (4 families) Acc | Grouped Panel (6 folds) Acc |
|---|---:|---:|---:|---:|---:|
| `majority_pass_rate` | `0.5167` | — | — | — | — |
| `panel_family_rate` (in-sample lookup) | `0.6167` | — | — | — | — |
| `role_rate` (leakage-sensitive lookup) | `0.8500` | — | — | — | — |
| **Analytical B-Spline MFKAN (`v1`)** | **`0.7333`** | **`0.2137`** | **`0.9250`** (Brier `0.0814`) | **`0.8688`** (Brier `0.1078`) | **`0.8500`** (Brier `0.1057`) |
| **Explicit `TomographicMLPBaseline` (BCE)** | **`0.9833`** | **`0.0227`** | **`0.9750`** | **`0.8875`** | — |

## Interpretation

- Under grouped generalization splits, the repaired analytical B-spline MFKAN decisively exceeds the leakage-sensitive simple baselines (`0.9250 > 0.8500` on leave-one-model-out; `0.8688 > 0.6167` on leave-one-family-out; `0.8500 > 0.6167` on leave-one-panel-out).
- However, on this 120-row sparse binary classification target (`passed_exploratory_gate`), the explicit `BCEWithLogitsLoss`-trained `TomographicMLPBaseline` outperforms the MSE-trained + train-Platt-calibrated MFKAN (`0.9750` vs. `0.9250` LOMO; `0.8875` vs. `0.8688` LOFO).
- Accordingly, `tomographic_mfkan_escalation_gate_v0` fails closed (`grouped_model_beats_mlp_baseline: false`, `grouped_family_beats_mlp_baseline: false`) and holds MFKAN as a diagnostic runner (`hold_mfkan_as_diagnostic_runner`). Continuous spatial-field regression (such as DKM/Orion `K_grid` energy surfaces) remains the regime where cubic B-spline MFKAN outperforms single-fidelity and discrete baselines, whereas binary gate classification on small one-hot tables favors direct logistic/BCE objectives unless MFKAN is trained end-to-end under a Bernoulli log-likelihood objective on continuous `Spearman` / margin targets.
