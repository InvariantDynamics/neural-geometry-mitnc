# Tomographic MFKAN Sparse-Basis / Firing-Cap / Bernoulli Objective Comparison (2026-12-24)

> **NG-2d disposition (2026-12-25).** The preregistered pass-or-retire decision contract `protocols/measurement_contracts/tomographic_mfkan_ng2d_decision_v0.json` consumed this ablation as bound evidence and rendered **`retired_from_tomographic_observer_line_pending_z3`** (all seven frozen variants hold the gate; the explicit MLP baseline remains ahead; no gate relaxation, rerun, or new inference). Reopening requires a separate Z3-scale preregistration with authorized grouped support. Disposition receipt (outside Git): `reports/2026-12-24-ng2-bspline-mfkan-evaluation/ng2d_disposition_receipt.json` (SHA-256 `ddebf7d10d5963e99d9332461a3e8189f67f27841c4db09edb982bfc323e77ae`).

## Claim boundary

- Evidence stage: `E1` diagnostic software instrumentation.
- Evidence class: `DIAGNOSTIC_TOMOGRAPHIC_MFKAN_SPARSITY_COMPARISON`.
- Claim classification: `tomographic_mfkan_sparsity_comparison_not_model_evidence`.
- Source dataset: cached NG-2 metadata-only 120-row Pythia Z1→Z2 surrogate dataset
  under `$NG_LAB_ROOT/reports/2026-12-24-ng2-bspline-mfkan-evaluation/`.
  No model weights, activations, or raw feature vectors were read or rendered by this comparison.
- Raw comparison output (outside Git):
  `$NG_LAB_ROOT/reports/2026-12-24-ng2-bspline-mfkan-evaluation/mfkan_sparsity_comparison.json`
  SHA-256: `6516bf49c0c5c87d4ef2ffff177014bfb1033bf43a24f924797bc460b7215ec0`.

## Mechanisms under test

- `BSplineKAN.basis_credit_report(...)`: per-spline-neuron firing rate, credit
  concentration, dense-neuron credit, top-10 credit share, neurons for 80% credit,
  and spline/base pair cancellation.
- `hidden_sparsity_l1`: L1 penalty on hidden activations.
- `firing_rate_cap` + `firing_rate_cap_weight`: straight-through hinge penalty on
  hidden-unit firing rates (`z > threshold`) above the cap.
- `objective="binary_cross_entropy"`: trains the B-spline layer raw output as a logit
  with Bernoulli log-likelihood; for MFKAN, `Phi_corr` is fit under BCE and `Phi_delta`
  is fit as an additive residual logit minimizing
  `BCE(sigmoid(Phi_corr(x, f_L(x)) + Phi_delta(x)), y_H)`.
- `calibration_method`: `platt` (historical in-sample-on-train calibration),
  `nested_platt`, `isotonic`, `nested_isotonic`, or `none`. Nested methods hold out
  `calibration_fraction` of high-fidelity training rows deterministically
  (`calibration_source = "nested_holdout"`), fit calibration only on that holdout, and
  fall back explicitly for very small samples.
- `activation_band_ablation(...)`: read-only drop-band and keep-above-threshold
  prediction impact by hidden-activation magnitude quantile.

## Exact command

```sh
cd .
uv run python - <<'PY'
import json
from pathlib import Path
from neural_geometry.tomographic_mfkan_comparison import build_sparsity_comparison

p = Path('$NG_LAB_ROOT/reports/2026-12-24-ng2-bspline-mfkan-evaluation')
report = build_sparsity_comparison(
    dataset=json.loads((p / 'surrogate_dataset.json').read_text()),
    contract=json.loads((p / 'mfkan_training_contract.json').read_text()),
    baseline_report=json.loads((p / 'surrogate_baseline.json').read_text()),
)
print(json.dumps(report, indent=2, sort_keys=True))
PY
```

## Results (`hidden_units = 16`, `epochs = 80`, cached NG-2 dataset)

| Variant | Primary Z1→Z2 acc | Primary Brier | LOMO acc | LOMO Brier | LOFO acc | LOFO Brier | Panel acc | Max hidden firing rate | Gate passed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Explicit BCE MLP baseline | 0.983333 | 0.022678 | 0.975000 | — | 0.887500 | — | — | — | reference control |
| Baseline MFKAN (MSE) | 0.733333 | 0.213678 | 0.925000 | 0.081436 | 0.868750 | 0.107767 | 0.850000 | 1.0000 | `false` |
| Bernoulli objective | 0.750000 | 0.245215 | 0.950000 | 0.042201 | 0.856250 | 0.139243 | 0.816667 | 1.0000 | `false` |
| Bernoulli + nested Platt | 0.733333 | 0.266696 | 0.825000 | 0.136429 | 0.837500 | 0.149181 | 0.766667 | 1.0000 | `false` |
| Bernoulli + nested isotonic | 0.733333 | 0.240451 | 0.825000 | 0.129443 | 0.762500 | 0.174787 | 0.816667 | 1.0000 | `false` |
| Firing cap `0.5`, weight `5.0` | 0.733333 | 0.201187 | 0.908333 | 0.068606 | 0.912500 | 0.093609 | 0.800000 | 0.5625 | `false` |
| Bernoulli + firing cap `0.5`/`5.0` | 0.733333 | 0.264800 | 0.958333 | 0.034081 | 0.818750 | 0.152614 | 0.816667 | 0.5625 | `false` |
| Bernoulli + L1 `0.01` + cap | 0.733333 | 0.264404 | 0.958333 | 0.033422 | 0.825000 | 0.151735 | 0.816667 | 0.5625 | `false` |

## Interpretation

- The Bernoulli objective improves leave-one-model-out accuracy and Brier score
  over the MSE baseline (`0.925000 -> 0.950000` and `0.081436 -> 0.042201`), and the
  Bernoulli + firing-cap variants reach `0.958333` LOMO accuracy with Brier
  `0.0334–0.0341`. This confirms that likelihood-aligned training is directionally
  useful on grouped model splits.
- Nested Platt and nested isotonic calibration are **worse**, not better: LOMO drops
  to `0.825000` and LOFO drops to `0.837500` / `0.762500`, with primary Brier
  `0.266696` / `0.240451`. The nested holdout is only 2–3 high-fidelity rows on this
  120-row dataset, so these negative results do not justify changing the gate.
- The gains do not transfer uniformly: LOFO accuracy drops under the Bernoulli
  objective (`0.868750 -> 0.856250`) and drops further with the firing cap
  (`0.818750–0.825000`), while primary Z1→Z2 Brier worsens relative to the MSE
  baseline (`0.213678 -> 0.245215–0.266696`). The firing cap does reduce maximum
  hidden firing rate from `1.0` to `0.5625` at cap `0.5`, so the mechanism is active,
  but it does not rescue the small-sample probability calibration.
- Every variant still fails `tomographic_mfkan_escalation_gate_v0`:
  `primary_beats_role_rate` is `false` (best primary accuracy `0.750000` vs.
  role-rate `0.850000`), and both `grouped_model_beats_mlp_baseline` and
  `grouped_family_beats_mlp_baseline` are `false` against the explicit BCE MLP
  baseline (`LOMO 0.975000`, `LOFO 0.887500`). The fail-closed decision remains
  `hold_mfkan_as_diagnostic_runner`.
- The sparse basis diagnostics describe the surrogate's own spline coefficients; they
  are not evidence that the underlying language model has interpretable attention
  neurons or that the MFKAN has recovered latent geometry mechanism.
- The next evidence-bearing step requires either substantially more grouped calibration
  rows (Z3 scale) or a calibration procedure that works under the existing tiny
  holdouts; the gate must not be relaxed to accommodate a variant.
