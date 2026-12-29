# Goodfire sparse attention-neuron basis → MFKAN / SNO / structural-observability bridge

Date: 2026-12-24

## External anchor (not evidence for our claims)

- Source: Nick Cammarata, Curt Tigges, Mathilde Papillon, Aidan Lim, Luna, Tom
  McGrath, **“Neuron-Based Attention Might Just Work”**, Goodfire Research,
  Dec 23, 2026.
- URL: https://www.goodfire.com/research/neuron-based-attention-might-just-work
- Article claims summarized below are the authors' claims about Inkling-2 Mini
  and Qwen3.5-2B. They are not evidence for Neural Geometry, MFKAN, SNO, or
  Structural Observability claims.

## What the article does

1. **Privileged neuron basis for QK attention.** Each query/key projection is
   replaced by a ReLU neuron layer whose sparse activations combine learned
   directions: `q = g ⊙ Σ_a z_a D_a`, `k = g ⊙ Σ_b z_b D_b`. The attention
   score decomposes over query/key neuron pairs:
   `q · k = Σ_{a,b} z_a z_b <d_a, d_b>`.
2. **Sparsity is structural, not post-hoc.** A firing-rate cap penalizes neurons
   that fire on more than `7%` of tokens. The authors report roughly 12 query
   and 15 key neurons active per head per token, with `2.9–3.4%` of neurons
   writing `90%` of L1 mass.
3. **Credit is measured against a centered advantage.** Per attention link they
   use `Δℓ(t,s) = ℓ(t,s) − mean_p ℓ(t,p)` and assign exact signed pair credit
   `C_{a,b}`. They report credit concentration, credit from dense neurons, and
   **pair cancellation** `Σ_{a,b} |C_{a,b}| / |Σ_{a,b} C_{a,b}|`.
4. **Causal credit varies by activation band.** Dropping activations by
   quantile band shows strong per-firing potency at high activations, while
   mid-strength bands can dominate aggregate impact because they fire more
   often.
5. **The neurons are the computation.** The replacement stays in the model and
   is evaluated against the native model's behavior; the authors do not claim
   every representation is a single neuron.

## Why this is directly analogous to our MFKAN / spline work

Our `BSplineKAN` already has a privileged local basis per edge:

```text
phi_{o,i}(u) = base_weight[o,i] * silu(u)
               + sum_m spline_weight[o,i,m] * B_{m,k}(u)
```

For cubic B-splines (`k=3`) at most `k+1 = 4` basis functions are active for
any input coordinate, before any sparsity training. The spline basis therefore
already supplies a form of local, per-token sparse support. What was missing was
the article's **accounting**: firing rates, credit concentration, dense-neuron
credit, credit-weighted firing rate, pair cancellation, and activation-band
causal credit.

### Implemented in this slice

- `neural_geometry/bspline_mfkan.py`:
  - `BSplineKAN.basis_credit_report(...)` — treats each `(output, input, basis)`
    spline coefficient as a neuron; reports per-layer and pooled firing,
    credit, dense-neuron share, top-10 share, neurons needed for 80% credit,
    mean active bases per input, and spline/base pair cancellation.
  - `MultiFidelityKAN.basis_credit_report(...)` — reports the same diagnostics
    separately for `low_fidelity`, `correlation`, and `delta`, plus an aggregate.
  - Optional `hidden_sparsity_l1` in `BSplineKANConfig` /
    `MultiFidelityKANConfig` (default `0.0`) — L1 penalty on hidden activations
    as a simple sparse-firing regularizer; default behavior is unchanged.
  - Optional straight-through firing-rate cap (`firing_rate_cap`,
    `firing_rate_cap_weight`, `firing_rate_threshold`; all disabled by default):
    hidden units with firing rate above the cap receive a straight-through hinge
    gradient, and the final maximum hidden firing rate and cap penalty are
    recorded in training summaries.
  - `BSplineKAN.activation_band_ablation(...)` and
    `MultiFidelityKAN.activation_band_ablation(...)` implement the article’s
    two read-only views: drop only one activation-magnitude band, and keep only
    activations above a quantile threshold.
  - `tomographic_mfkan_training_runner.py` records a compact
    `basis_credit_summary` per split, accepts the sparsity/cap configuration via
    API and CLI, and exposes `BsplineMFKANClassifier` diagnostics. It does not
    alter the claim boundary or training gate.
- `tomographic_mfkan_comparison.py`: `build_sparsity_comparison(...)` runs
  baseline, hidden-L1, firing-cap, and combined variants through the existing
  grouped LOMO/LOFO, panel-family, and explicit MLP baseline gates.
- Shared core synced to `orion-cartography-suite` and `distributed-knowledge-mesh`;
  `KANSurrogate.basis_credit_report(...)` is available in both wrappers.
- Tests: `tests/test_basis_credit.py`,
  `tests/test_bspline_mfkan.py`,
  `tests/test_tomographic_mlp_baseline.py`, plus backend tests in Orion and DKM.

Validation commands:

```sh
uv run pytest tests/test_basis_credit.py tests/test_bspline_mfkan.py \
  tests/test_tomographic_mfkan_training_runner.py \
  tests/test_tomographic_mfkan_comparison.py -q
```

### Evidence class and limits

- Software instrumentation only (`E1`): these are deterministic diagnostics over
  the surrogate's own spline coefficients.
- It does **not** show that Pythia, any language model, or the MFKAN's latent
  space has interpretable “neurons”; it does not establish attention-neuron
  interpretability, mechanism, compression, or scientific validity.
- It does **not** by itself change the NG-2 gate verdict. NG-2 still holds
  because the MSE-trained MFKAN is below the explicit BCE MLP baseline on the
  120-row Z1→Z2 evaluation. A future NG-2b slice should combine this sparse-basis
  instrumentation with Bernoulli log-likelihood training and train-only
  calibration before re-running the grouped-split comparison.

## Mapping to structural observability and SNO (proposed, not yet implemented)

### Structural Observability (`structural-observability-algorithms`)

The S_frame affinity and top-k neighborhoods are a sparse directed support graph
over nodes, just as the QK neurons induce a sparse support graph over feature
directions. A useful follow-on slice is to compute the same concentration and
credit vocabulary over **observer frames**, not neural weights:

- row support count / mean active neighbors per node,
- credit concentration of each node in the backward-diffusion potential and in
  the ranking score,
- dense-node share at a declared support threshold (analogue of “credit from
  dense neurons”),
- telemetry-blind node firing (`telemetry_observability <= epsilon`) separated
  from topology-supported nodes, matching the article's separation of
  activation sparsity from causal credit,
- an explicit ablation band over node-support tiers rather than only top-level
  node removal.

This is a proposed adapter/reporting slice; no SOA schema change is made here.

### SNO (`neural-geometry` receipts)

SNO's G3/G4 metrics (`PSE_v1`, `Spearman_fidelity`, `LGD_v1`,
`neighbor_edge_recall`, `PS_v1`) are frame-level readouts, not neuron-level
mechanisms. The safe incorporation is metadata-only:

- attach `basis_credit_summary` to tomographic/MFKAN receipts (done for the
  tomographic training run splits),
- require any SNO claim that cites basis concentration to state that it is a
  diagnostic of a surrogate, not of the underlying model's attention,
- preserve all existing claim-rung ceilings and `NO_AUTHORITY` boundaries.

## NG-2 sparsity/cap comparison result

Running `build_sparsity_comparison(...)` on the 120-row cached NG-2 Pythia
dataset produced the comparison recorded in
[`docs/tomographic-mfkan-sparsity-ablation-20261224.md`](../tomographic-mfkan-sparsity-ablation-20261224.md):
the firing cap reduced maximum hidden firing rate from `1.0` to `0.5625`, the
combined configuration preserved `0.925` LOMO accuracy and improved LOFO to
`0.89375` (from `0.86875`) and primary Brier to `0.200272` (from `0.213678`),
but every variant still failed the fail-closed
`tomographic_mfkan_escalation_gate_v0` because the explicit BCE MLP baseline
remained stronger on grouped splits. No claim escalation is made.

## Recommended next slices

1. **NG-2c (MFKAN likelihood/calibration repair) — implemented:** the B-spline
   KAN and MFKAN now support `objective="binary_cross_entropy"` including additive
   residual-logit `Phi_delta` training, and `build_sparsity_comparison(...)`
   evaluated the Bernoulli variants under the existing grouped LOMO/LOFO and
   explicit MLP baseline gates. Results are recorded in
   [`docs/tomographic-mfkan-sparsity-ablation-20261224.md`](../tomographic-mfkan-sparsity-ablation-20261224.md);
   the gate remains `hold_mfkan_as_diagnostic_runner`. Nested Platt/isotonic
   calibration was also evaluated and is a preserved negative result:
   LOMO/Lofo fall to `0.825000` / `0.837500–0.762500` with only 2–3 holdout rows.
   The next calibration step requires larger grouped support (Z3 scale) or a
   small-sample calibration procedure.
2. **SOA basis-credit report:** add a metadata-only node-support/credit diagnostic
   to SOA v1 output (separate from `ShadowRecord` schema evolution), with
   shuffled-anomaly and time-permuted negative controls.
3. **DKM/Orion integration:** surface `basis_credit_report` and activation-band
   ablation in the 4-way parity readout and KAN-JSON v1.1 metadata only when
   explicitly requested, keeping the additive schema backward-compatible.

## Risks / rollback

- Risk: treating high basis concentration as evidence of interpretability or
  causal mechanism. Mitigation: every report is labeled diagnostic-only and
  cannot alter claim gates.
- Risk: sparse-basis regularization degrading predictive performance. Mitigation:
  `hidden_sparsity_l1` defaults to `0.0`, all existing tests and benchmark
  defaults are unchanged, and any non-zero setting must be validated against a
  matched baseline.
- Rollback: revert the `basis_credit_report` methods and optional config field;
  no persisted artifact schema depends on them yet.
