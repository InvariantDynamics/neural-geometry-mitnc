# ADE-STE-001 — Research Body and Stack Status Report

| Field | Value |
| --- | --- |
| Document ID | `ADE-STE-001` |
| Title | Research Body and Stack Status Report |
| Date | 2026-12-24 |
| Revision | 1.0 |
| Status | Current snapshot after roadmap Waves S1–S2, NG-1, NG-2, G5 producer port, and sparse-basis/Bernoulli work |
| Evidence posture | E0–E2 only where explicitly stated; no claim above the recorded evidence stage |
| Deployment/execution authority | `NO_AUTHORITY` |
| Producer | Resonance Systems / Invariant Dynamics Holdings LLC |

## 1. Purpose

No prior `ADE-STE-001` template was found in the workspace; this document establishes the
identifier and structure for the status report. It records the current state of the
research body and software stack after the 2026-12-24 cross-stack work. It separates:

1. **Implemented and validated software** (E1),
2. **Empirical scientific results** (bounded E2 where applicable),
3. **Negative or blocked results**,
4. **Next work that is not yet implemented or authorized**.

All revisions below are current `origin/main` heads observed on 2026-12-24 unless a
different branch is named.

## 2. Evidence framework

The research repos use this evidence scale:

| Stage | Meaning |
| --- | --- |
| `E0` | Theory, definition, or hypothesis |
| `E1` | Implemented instrument or executable contract |
| `E2` | Internally validated synthetic or controlled result |
| `E3` | Externally relevant benchmark or domain validation |
| `E4` | Independent replication |
| `E5` | Mechanistic or strongly causal support where the domain permits it |

A passing software test does not upgrade a scientific claim. A synthetic or exact-roster
result is not automatically E3. All operational and product surfaces remain bounded by
their own evidence and authority ceilings.

## 3. Research body

### 3.1 Structural Neural Observability / Neural Geometry

The core research question is whether a model or system exposes stable,
observer-conditioned structural geometry that can be measured from behavior and
activations rather than assumed. The implementation body includes:

- formal SNO metrics (`PSE_v1`, `Spearman_fidelity`, `LGD_v1`,
  `neighbor_edge_recall`, `PS_v1`);
- cyclic tomographic metrics and OSTER object-model contracts;
- known-geometry generator/evaluator contracts (Stage 2A–2G);
- tomographic surrogate and MFKAN training/comparison/ablation packages;
- Neural Atlas static read-model, bundle, and release-review contracts.

### 3.2 System Resonance

The System Resonance harness defines the eight-component resonance certificate,
preregistration/execution boundaries, G3R/G4/G5 sequencing, and fail-closed scientific
package validators. Its G4 v0.4 result is the current strongest empirical anchor for a
bounded computational-reducibility claim.

### 3.3 Structural Observability

`structural-observability-algorithms` owns `FrameRecord`, `MOFRecord`, `RankingRecord`,
`CalibrationRecord`, and `ShadowRecord` semantics. Its v1 implementation adds baseline
shift, causal lag alignment, shadow-aware diffusion, observation-aware blending, telemetry
observability, and paired observer-frame comparison.

### 3.4 Neural Stratum

Neural Stratum supplies local routing / field contracts and an L2/L3 export bridge for
observer-frame systems. Its bridge is now on `origin/main` at `692c856`.

### 3.5 OFS and OFS Runtime

`observer-frame-system` (OFS Core) is the domain-independent observer-frame and evidence
contract kernel. `ofs-runtime` is the consumer runtime. OFS originates only
`NO_AUTHORITY`.

### 3.6 DKM, Orion, Reliability Instrumentation, InvariantComputer

- **DKM** (`distributed-knowledge-mesh`): edge KAN runtime, `stitcher-go`, batch/online
  Bayesian inversion, and 4-way parity benchmarking.
- **Orion** (`orion-cartography-suite`): Orion artifact building, surrogates, parity,
  cartography, and scientific backtest/shadow evaluation.
- **Reliability instrumentation**: Horizon reliability contracts, MOF adapters, and
  reliability projections.
- **InvariantComputer**: native macOS SwiftUI client + Go runtime + protobuf contracts;
  read-only scientific bundle import is on upstream `main`.

## 4. Current stack baseline

| Repository | Current `origin/main` | Role / current status |
| --- | --- | --- |
| `neural-geometry` | `83be785` | SNO metrics, tomographic MFKAN, B-spline KAN/MFKAN core, G5 producer entrypoint, Neural Atlas contracts |
| `systems-resonance` | `fa7584d` | G4 v0.4 receipt, G5 v0.4 preregistration/preflight, fail-closed consumer validators |
| `structural-observability-algorithms` | `7970629` | SOA v1 records, shadow-aware diffusion, observer-frame comparison |
| `structural-observability` | `19c73b7` | Theory spine / canonical structural-observability interfaces |
| `structural-spectrography` | `498d911` | Closed v0.1 spectral envelopes |
| `neural-observatory` | `e5a5bce` | Biological / cross-domain tomography and notebook contracts |
| `observer-frame-system` | `aa2b5e7` | OFS Core `0.1.0.dev12` tracked source + additive reference-only adapters |
| `ofs-runtime` | `5e7c870` | Active OFS Core selection `0.1.0.dev15`; records isolated `0.2.0a1` candidate digests |
| `distributed-knowledge-mesh` | `faab0d7` | Edge KAN runtime, KAN-JSON v1.1, stitcher contracts, 4-way parity |
| `orion-cartography-suite` | `442be68` | Orion SOA v1 builder + analytical B-spline KAN/MFKAN surrogate wrapper |
| `reliability-instrumentation` | `d935c9d` | Reliability contracts; SOA v1 propagation is still a next slice |
| `Orion-platform` | `2bc44427` | Operator workflow / presentation surface |
| `neural-stratum` | `692c856` | SOA v1 shadow / Spectrography v0.1 / OFS L3 export bridge |
| `invariantcomputer` | `99d51ca` | SHA-256 verified read-only OFS scientific bundle import |

## 5. Completed work and results

### 5.1 NG-1 — G4 v0.4 confirmatory result (E2 exact-roster)

Evidence document: `systems-resonance/docs/research/neural-geometry-g4-primary-result-v0.4.md`

- Model: `EleutherAI/pythia-410m-deduped`, revision `c4fc8d58`, 8 attested files,
  `1,824,952,788` bytes, CPU `float32`, `local_files_only=True`.
- Roster: 36 prompt sets → 6 excluded → 30 unique-sequence sets → 13 prompt-text-disjoint
  components → `shortcut_training` 14, `shortcut_calibration` 6, `primary_evaluation` 6,
  `replication` 4 sealed.
- Firewall: `0` duplicate prompt sequences, `0` cross-split shared prompt texts, primary
  split `50%` structured (3 structured + 3 controls).
- Full-rank checks: `train_input` `4/4` (`cond 5.75`), `train_target` `4/4` (`cond 7.06`),
  `flat_train` `4/4` (`cond 10.93`).
- Direct replay: `max_state_abs_err = 0.0`, `max_vec_abs_err = 0.0`.
- Primary macro normalized RMSE: **`0.419148 <= 0.50`** (`selected_penalty = 1.0`).
- Controls: `layer_persistence = 0.643210`, `training_mean = 1.068822`,
  `flat_feature_ablation = 1.278931`.
- Nulls (`B = 1000`, `seed = 72021`): row permutation `p = 0.000999`;
  coupled family-block permutation `p = 0.000999`.
- FLOP accounting: `extrapolated_from_primary_subset = false`, break-even `46.65` queries,
  recurring-60 log gain `+0.099851`.
- Verdict: `PASS`; G5 ruling:
  `ELIGIBLE_FOR_SEPARATE_G5_REAUTHORIZATION` under a new G5 v0.4 protocol.

Retained caveats:

1. Only `4/6` primary groups are `<= 0.50`; the 3 structured primary groups have macro
   normalized RMSE `0.604975` (controls `0.233322`).
2. This is an exact-roster E2 result; it does not establish cross-model transfer, fresh-prompt
   generalization, scaling, allometry, mechanism, operational savings, or product readiness.
3. G5 has **not** been executed or authorized.

### 5.2 G5 v0.4 preregistration and producer entrypoint (E1, blocked)

- `systems-resonance` `fa7584d` adds the v0.4 preregistration/preflight validator, retiring
  v0.2/v0.3 and binding the G4 v0.4 receipt. It verifies the frozen 5×4 formal-v1 map,
  train-only median/IQR normalizer, cross-split firewall, 9 frozen cells, 26 opened groups,
  4 sealed replication groups, and `execution_authorized = false`.
- `neural-geometry` `4b1f4c3` (included in `83be785`) adds the guarded producer command
  `ng-run-system-resonance-g5-localization` and package validator
  `ng-validate-system-resonance-g5-localization-package`.
- Validation uses a fake Pythia-shaped runtime only. No model cache, weights, neural-lab
  payload, or replication group was opened.
- The command still refuses execution until a source-bound v0.4 execution protocol,
  matching preflight receipt, exact commit/source hashes, model attestation, absent
  outside-Git output paths, and separate explicit one-shot authorization exist.

### 5.3 Wave S1 — Orion + DKM SOA v1 cutover and analytical KAN/MFKAN (E1 + diagnostic)

Implemented in `orion-cartography-suite` `442be68` and `distributed-knowledge-mesh`
`faab0d7`:

- Orion `--engine v1` builder backed by `structural_observability.v1`, emitting `K_grid`
  plus additive `shadow_map` (`telemetry_blind_nodes`, `telemetry_blind_mask`,
  `guidance_inconsistency_grid`, `shadow_gap_detected`, censored-observation readout).
- Legacy `--engine legacy_ps_suite` retained for before/after parity.
- Vectorized pure-NumPy cubic B-spline KAN with exact analytical 1st/2nd derivatives,
  held-out validation tracking, fail-closed backend selection, and coupled MFKAN
  `f_H(x) = Phi_corr(x, f_L(x)) + Phi_delta(x)`.
- Edge `KANRuntime` telemetry observability and KAN-JSON v1.1; `stitcher-go` contracts
  preserve additive fields.
- Deterministic shadow-gated inversion routing in
  `inference/invert_batch.py:evaluate_shadow_gate`.

Matched 4-way parity readout
(`distributed-knowledge-mesh/benchmarks/orion_dkm_parity/artifacts/wave_s1_4way/`):

| Regime / arm | Root MRR | Top-1 | Top-3 | Surrogate val RMSE | Magnitude RMSE | HF patches saved |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full — legacy `ps_suite` + MLP | 0.2307 | 0.1667 | 0.1667 | 0.1143 | 0.1681 | 0% |
| Full — SOA v1 + B-spline | 0.8750 | 0.7500 | 1.0000 | 0.0645 | 0.1686 | 0% |
| Full — SOA v1 + MFKAN | 0.8750 | 0.7500 | 1.0000 | 0.1020 | 0.1703 | 0% |
| Full — SOA v1 + MFKAN + shadow gate | 0.8750 | 0.7500 | 1.0000 | 0.1020 | 0.1717 | 75.00% |
| Partial (root-censored + 25% dropout) — legacy | 0.1080 | 0.0000 | 0.0833 | 0.1198 | 0.1607 | 0% |
| Partial — SOA v1 + B-spline | 0.6264 | 0.5000 | 0.7500 | 0.0854 | 0.1564 | 0% |
| Partial — SOA v1 + MFKAN | 0.6264 | 0.5000 | 0.7500 | 0.1574 | 0.1580 | 0% |
| Partial — SOA v1 + MFKAN + shadow gate | 0.6264 | 0.5000 | 0.7500 | 0.1574 | 0.1583 | 48.33% |

Preserved limitations: 2D grid localization error remains `9.65–12.91` cells despite
strong discrete root ranking, `lead_time_mean` remains negative (`-12.42` to `-13.92`
steps), and the pure-NumPy B-spline path is slower in wall-clock fit/gradient time than
the legacy MLP at this grid size.

### 5.4 Wave S2 — OFS Core reference-only adapter surface (E1)

Implemented in `observer-frame-system` (`aa2b5e7`):

- Additive, removable adapters for SOA v1 (`RankingRecord`, `CalibrationRecord`,
  `ShadowRecord` v1.0), KAN-JSON v1.1 / MFKAN surrogate receipt metadata, Neural Stratum
  Stage L3, Structural Spectrography closed v0.1, and Neural Geometry / G4 v0.4 receipts
  with claim-rung ceilings.
- `validate_adapter_removal.py` confirms the full legacy suite remains green when the
  adapter directory is physically absent.
- Validation on merged `origin/main`: `make check` -> **820 passed**;
  adapter removal -> **767 passed / PASS**.
- OFS root tracked version remains `0.1.0.dev12` to preserve frozen historical tests; an
  isolated `0.2.0a1` wheel/sdist candidate was built and its digests recorded in
  `ofs-runtime/runtime/release-candidates/observer-frame-system-0.2.0a1.json`.
- `ofs-runtime` active selection is OFS Core `0.1.0.dev15`; the `0.2.0a1` candidate is
  `BUILT_OUTSIDE_GIT_NOT_RUNTIME_ADOPTED`.
- OFS adapter pins currently reference `neural-geometry` `0896c3c` and
  `systems-resonance` `fa7584d`; `neural-geometry` main later advanced to `83be785` via the
  Goodfire/sparse-basis merge, so the pin is a reviewed baseline, not an automatic live pin.

### 5.5 NG-2 — tomographic B-spline MFKAN, MLP baseline, and sparse-basis work (E1, gate holds)

Implemented in `neural-geometry` `83be785`:

- Replaced the old `AdditiveBasisClassifier` with a true coupled
  `Z1_COARSE_MORPHOLOGY -> Z2_REGIONAL_TOMOLOGY` B-spline MFKAN.
- Added explicit `TomographicMLPBaseline` and comparison binding.
- Added `basis_credit_report(...)`, optional `hidden_sparsity_l1`, straight-through
  `firing_rate_cap`/weight/threshold, and `activation_band_ablation(...)`.
- Added `objective="binary_cross_entropy"` with additive residual-logit `Phi_delta`
  training.
- Added `calibration_method` options: `platt`, `nested_platt`, `isotonic`,
  `nested_isotonic`, `none`.
- Shared core and wrapper are present in Orion and DKM.

Cached 120-row Pythia Z1→Z2 comparison (`hidden_units=16`, `epochs=80`):

| Variant | Primary acc | Primary Brier | LOMO acc | LOFO acc | Max hidden firing rate | Gate |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| Explicit BCE MLP baseline | 0.983333 | 0.022678 | 0.975000 | 0.887500 | — | reference |
| Baseline MFKAN (MSE) | 0.733333 | 0.213678 | 0.925000 | 0.868750 | 1.0000 | `false` |
| Bernoulli objective | 0.750000 | 0.245215 | 0.950000 | 0.856250 | 1.0000 | `false` |
| Bernoulli + nested Platt | 0.733333 | 0.266696 | 0.825000 | 0.837500 | 1.0000 | `false` |
| Bernoulli + nested isotonic | 0.733333 | 0.240451 | 0.825000 | 0.762500 | 1.0000 | `false` |
| Firing cap `0.5`, weight `5.0` | 0.733333 | 0.201187 | 0.908333 | 0.912500 | 0.5625 | `false` |
| Bernoulli + firing cap | 0.733333 | 0.264800 | 0.958333 | 0.818750 | 0.5625 | `false` |
| Bernoulli + L1 `0.01` + cap | 0.733333 | 0.264404 | 0.958333 | 0.825000 | 0.5625 | `false` |

Result: the Bernoulli objective and firing cap are mechanically active and improve some
grouped metrics (best LOMO `0.958333` with Bernoulli + cap), but **every variant fails**
`tomographic_mfkan_escalation_gate_v0`. The MLP baseline remains stronger on grouped
splits, and primary Z1→Z2 accuracy remains below role-rate. The decision remains
`hold_mfkan_as_diagnostic_runner`.

Raw comparison artifact:
`$NG_LAB_ROOT/reports/2026-12-24-ng2-bspline-mfkan-evaluation/mfkan_sparsity_comparison.json`
SHA-256: `6516bf49c0c5c87d4ef2ffff177014bfb1033bf43a24f924797bc460b7215ec0`.

### 5.6 Neural Stratum bridge and InvariantComputer bundle import (upstream E1)

- `neural-stratum` `692c856`: adds `src/neural_stratum_dev/soa_ofs_bridge.py` and tests for
  SOA v1 shadow, Structural Spectrography v0.1, and OFS L3 digest-pinned export.
  `make check` -> **1102 passed** plus Stage 0A/0B contract validation.
- `invariantcomputer` `99d51ca`: adds SHA-256 verified read-only OFS scientific bundle
  import in Go runtime + Swift client, with
  `docs/NEURAL_ATLAS_SCIENTIFIC_BUNDLE_IMPORT.md` and
  `fixtures/neural-atlas-bundle.v1.json`. The local main checkout also contains unrelated
  uncommitted flight-plan work that was not reviewed or modified.

## 6. System-level scorecard

| Stack level | Harness | Current result | Claim limit |
| --- | --- | --- | --- |
| Structural Observability | `structural_observability.v1` / SOA v1 4-way parity | Full root MRR `0.8750` vs legacy `0.2307`; partial `0.6264` vs `0.1080` | Synthetic diagnostic; 2D localization and lead time limitations remain |
| Analytical KAN/MFKAN | Orion/DKM/NG unit tests + 4-way parity | Exact derivative tests pass; B-spline core shared across three repos | Software conformance, not model-mechanism evidence |
| DKM inversion/stitching | `run_parity.py --mode 4way` | 96 rows, 12 trials/regime; shadow gate saves `48.33%–75.00%` HF inversions | Synthetic diagnostic; no deployment claim |
| OFS boundary | `observer-frame-system` `make check` | `820 passed`; adapter removal `767 passed / PASS` | Reference-only binding; `NO_AUTHORITY` |
| Neural Stratum / OFS L3 | `neural-stratum` `make check` | `1102 passed` | Bridge software only; no evidence promotion |
| Neural Geometry / G4 | `systems-resonance` G4 replay | G4 v0.4 PASS; grade E2 exact-roster | Does not establish general reduction or resonance |
| G5 | `system_resonance.neural_g5_v04` + fake-runtime tests | Valid but blocked; `execution_authorized = false` | No G5 measurement exists |
| NG-2 MFKAN | cached 120-row Z1→Z2 comparison | Gate `false`; MLP baseline stronger | No claim escalation; next step needs more support or better small-sample calibration |

## 7. Negative results and blockers (must remain visible)

1. **G4 v0.3 remains permanently invalidated.** Historical `LGD == PSE` duplication and
   `compass_octants` cross-split leakage are preserved as negative audit evidence.
2. **G5 is not executed.** G5 v0.4 preregistration is valid but blocked; no protocol v0.4
   execution file, preflight receipt, or one-shot authorization currently exists.
3. **NG-2 MFKAN remains on hold.** Bernoulli training improves LOMO/Brier, but the explicit
   BCE MLP baseline still wins on grouped splits and primary accuracy remains below the
   role-rate baseline.
4. **Nested Platt/isotonic calibration is a negative result on this 120-row dataset**
   (2–3 held-out calibration rows are too few).
5. **Firing-rate cap is active but not a universal gain.** It reduces max hidden firing rate
   from `1.0` to `0.5625` at cap `0.5`, while some grouped metrics improve and others fall.
6. **OFS adapter pin drift:** OFS correctly tracks the frozen historical source contract, but
   its current NG pin (`0896c3c`) is behind `neural-geometry` main (`83be785`). Refresh only
   through the governed OFS pin/release process.
7. **Reliability instrumentation / Orion-platform SOA v1 propagation is not yet implemented**
   (Wave S3 remains open).

## 8. Validation ledger

Commands run during this work:

- `neural-geometry`: `uv run pytest -q` -> **1557 passed** (on the branch state merged into
  `main`; post-merge targeted tests passed)
- `neural-geometry`: `uv run ng-validate-project-governance --repo-root .` -> **valid: true**
- `neural-geometry`: `uv run pytest tests/test_bspline_mfkan.py tests/test_basis_credit.py tests/test_tomographic_mlp_baseline.py tests/test_tomographic_mfkan_training_runner.py tests/test_tomographic_mfkan_comparison.py -q` -> passed
- `neural-geometry`: `uv run python scripts/validate_stage.py no-model-repo-local` -> exit
  `0` on the pre-final mechanism tree
- `observer-frame-system`: `make check` -> **820 passed**; adapter removal **767 passed / PASS**
- `orion-cartography-suite`: `PYTHONPATH=src uv run --extra dev pytest -q` -> **50 passed**
- `distributed-knowledge-mesh`: edge-agent pytest -> **18 passed**; inference/orion pytest ->
  **12 passed**; `stitcher-go` `go test ./...` -> passed
- `systems-resonance`: G4 v0.4 + G5 v0.4 tests -> **8 passed**; G4 receipt replay ->
  `valid: true`, `macro_error = 0.41914834509782706`
- `neural-stratum`: `make check` -> **1102 passed** plus Stage 0A/0B contract validation
- `ofs-runtime`: candidate JSON validation -> passed; active selection manifest remains
  valid at OFS Core `0.1.0.dev15`

## 9. Risks and claim boundaries

1. **Evidence inflation risk:** software conformance, synthetic controls, and exact-roster
   E2 results must not be presented as E3/E4 or as product readiness.
2. **Observer-frame leakage risk:** prompt-text and group firewalls are mandatory; do not
   merge new prompt sets into training/evaluation without re-checking exact hashes.
3. **G5 authority risk:** do not invoke the G5 producer until the absent v0.4 execution
   protocol, consumer validator, preflight, and one-shot authorization are all present.
4. **Calibration overclaim risk:** the nested calibration failure shows that small-support
   calibration can look plausible but degrade grouped performance; keep the gate unchanged.
5. **Cross-repo pin drift risk:** OFS adapter pins, `ofs-runtime` core selection, and
   `neural-geometry` main can diverge; every promotion should record exact digests.
6. **Uncommitted work risk:** `invariantcomputer` has local uncommitted flight work and
   `systems-resonance`/others may have manuscript or local-only files; these are preserved,
   not silently discarded.

## 10. Next slice queue

1. **NG-2d / Z3-scale calibration:** either add more grouped calibration rows at Z3 scale or
   use a calibration scheme that works with tiny holdouts; require grouped LOMO/LOFO and
   explicit MLP baseline to still pass before any gate change.
2. **Wave S3:** upgrade `reliability-instrumentation` MOF adapter additively to accept
   SOA v1 `FrameRecord`/`MOFRecord`/`ShadowRecord` and carry
   `telemetry_observability`, `shadow_gap_detected`, and `telemetry_blind_nodes` through
   `structural_ablation.py` and `orion_capture_adapter.py`; add fail-closed abstention in
   Orion-platform projections.
3. **G5 consumer contract:** add the independent Systems Resonance v0.4 execution protocol,
   preflight receipt, and package validator that bind `neural-geometry`'s producer commit
   and exact file hashes. Do not execute G5.
4. **OFS release-line reconciliation:** refresh OFS adapter pins to the final
   `neural-geometry` head (`83be785`) and decide whether the isolated `0.2.0a1` candidate
   remains useful against active OFS Core `0.1.0.dev15`; only through the release tooling.
5. **Wave S4/S5 integration:** validate `neural-stratum` bridge → OFS L3 adapter →
   `invariantcomputer` `99d51ca` import with digest/tamper tests; keep `VIEW_ONLY` and
   `Act: DISABLED`.
6. **NG-3 to NG-6:** capacity-jump multi-scale ladder, Vietoris-Rips persistent homology +
   Hellinger behavior alignment, biological `MC_Maze_Small` v0.2, and OFS-bound
   `neural-atlas-bundle.v1` ingestion.

## 11. Anchor and artifact index

- G4 v0.4 result:
  `systems-resonance/docs/research/neural-geometry-g4-primary-result-v0.4.md`
- G4 v0.4 receipt:
  `systems-resonance/artifacts/reference/neural-geometry-pythia410m-g4-primary.v0.4/receipt.json`
  (`receipt_sha256 = 743f26654ea07d3ab594fa433e31757eb39eced4786e5ff5f795fca189d40b4b`)
- G4 v0.4 replay records:
  `systems-resonance/artifacts/reference/neural-geometry-pythia410m-g4-primary.v0.4/group_records.jsonl`
  (`sha256 = 63befd1b213bcdb0a3fd208692bdab62935bd32245c79a9bc9e748462877636a`)
- G5 v0.4 preregistration:
  `systems-resonance/protocols/neural-geometry-pythia410m-g5-fixed-map-localization-preregistration.v0.4.json`
- SOA v1 4-way readout:
  `distributed-knowledge-mesh/benchmarks/orion_dkm_parity/artifacts/wave_s1_4way/four_way_readout.json`
- NG-2 MFKAN evaluation:
  `neural-geometry/docs/tomographic-mfkan-ng2-evaluation-20261224.md`
- NG-2 sparsity/cap/Bernoulli comparison:
  `neural-geometry/docs/tomographic-mfkan-sparsity-ablation-20261224.md`
- Goodfire sparse-attention bridge:
  `neural-geometry/docs/plans/goodfire-sparse-attention-basis-bridge-2026-12-24.md`
- OFS `0.2.0a1` candidate manifest:
  `ofs-runtime/runtime/release-candidates/observer-frame-system-0.2.0a1.json`
- External anchor: Cammarata, Tigges, Papillon, Lim, Luna, McGrath,
  *“Neuron-Based Attention Might Just Work”*, Goodfire Research, 2026-12-23,
  https://www.goodfire.com/research/neuron-based-attention-might-just-work
  (external anchor only; not evidence for our claims).
