# Structural Neural Observability: Observer Frames, Frozen Metrics, and a Fail-Closed Evidence Platform

## Comprehensive Program Report v1.0

> **Status notice (2026-12-28):** This report is preserved as a **sanitized historical source snapshot (v1.0, 2026-12-25)** and is **superseded by [`Structural_Neural_Observability_Academic_Paper_v4_0.md`](Structural_Neural_Observability_Academic_Paper_v4_0.md)**. Internal corpus filenames, private repository commit hashes, and unpublished working-draft titles have been redacted for public release.
>
> **License:** Distributed under the **MIT + No Capture License (`MITNC-1.1`)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.1`). All text and data mining rights are reserved against Excluded Parties as defined in `LICENSE`.

**Author:** Zachary C. Nickens — Invariant Dynamics Holdings LLC
**Date:** 2026-12-25
**Classification:** Research protocol and evidence-state report. Not a product specification, regulatory submission, safety certification, or commercial plan.
**Evidence discipline:** Every claim below carries an explicit evidence stage (E0 theory; E1 implemented instrument or executable contract; E2 internally controlled or synthetic result; E3 externally relevant benchmark or domain validation; E4 independent replication; E5 mechanistic or strongly causal support). No claim in this report exceeds E2, and no E2 result here is synthetic-to-real generalized.
**Authority:** `NO_AUTHORITY`. All integration surfaces described are `VIEW_ONLY` with `Act: DISABLED`. One-shot execution flags referenced by the underlying contracts were not invoked for this report.

---

## Abstract

Probes, sparse features, projections, surrogate observers, dashboards, and intervention paths are *observer frames*: maps that cast a neural system's latent structure into a human- or machine-consumable shadow. The Structural Neural Observability (SNO) program asks a narrow question with broad consequences: under what declared conditions does an observer frame preserve enough intrinsic metric, topology, density, neighborhood, and behavior correspondence to support reliable interpretation, monitoring, reconstruction, and — eventually, behind explicit gates — simulation-only navigation?

This report consolidates the program through 2026-12-25. It supersedes the metric definitions of the v1.3-alpha monograph line with the frozen formal-v1 contract (`PSE_v1`, `PS_v1`, `SO_v1`, `LGD_v1`, `LGDisc_v1`), records what the executed evidence does and does not establish, preserves every negative result without retuning, and states the falsifiability conditions that would force revision. The strongest positive result to date is narrow: a frozen 4-to-4 affine-ridge map predicted one Pythia-410M layer-24 formal-v1 metric vector from the layer-12 vector across an exact 26-group roster with macro normalized RMSE `0.419148 ≤ 0.50` against both row and coupled family-block permutation nulls (`p = 0.000999`), while only four of six primary groups met tolerance and the structured subgroup sat at `0.604975`. The most instructive results are negative: a calibration failure, two development failures, a nullified safety interpretation, an invalidated predecessor primary, and an escalation gate that still prefers an explicit MLP baseline over a multifidelity Kolmogorov–Arnold surrogate observer. The program publishes results regardless of outcome; this report exists because the outcome so far is mixed, bounded, and instructive.

**Keywords:** structural neural observability; observer frames; neural geometry; projection shadow; preregistration; fail-closed evaluation; negative results; persistent homology; information geometry; surrogate observers.

---

## 1. Introduction

A line is not a circle. A linear probe that reports high variance explained on a cyclic concept has not recovered the circle; it has measured the shadow its own projection casts. The interpretability field has produced strong tools for reading those shadows — sparse autoencoders, probes, feature dictionaries — and strong external evidence that some model features are irreducibly multidimensional (Engels et al. 2024, circular weekday and month features) and that geometry-aware steering can follow behavior manifolds better than linear steering on selected tasks (Wurgaft et al. 2026, arXiv:2605.05115, preprint; Goodfire's neural-geometry research agenda, lab post). Those anchors motivate the object of study. They do not answer the observability question: for a given frame, task, and budget, how much of the latent structure survives observation, and what does the surviving structure license?

SNO treats that as a measurement problem with a governance problem attached. The measurement problem: define frame-relative fidelity metrics that can fail, compute them under frozen contracts, and keep the failures. The governance problem: ensure that no dashboard, surrogate, or certificate silently outruns its evidence — that every result is bound to a preregistered contract, a declared split, a digest-pinned artifact chain, and an explicit ceiling on what may be concluded.

We hypothesize that observability and intervenability are coupled properties of concept manifolds: that frames preserving more intrinsic structure will, on average, support lower-cost, lower-collateral intervention paths. This report does not establish that coupling. The evidence boundary is sharper than the hypothesis: what exists today is (i) a frozen metric contract with validated software semantics, (ii) one bounded E2 exact-roster reducibility result on a single model, query, frame, and cost profile, (iii) a synthetic known-geometry line with both passes and preserved failures, (iv) a cross-stack instrumentation layer that keeps every surface read-only, and (v) a documented set of nullifications that removed earlier, stronger interpretations. Here is what would falsify us: failure of the frozen metrics to separate known positive geometry from matched destructive controls under held-out conditions; failure of the frozen G4 v0.4 map to beat its frozen controls on the sealed replication groups once — and only once — they are legitimately opened; or a legitimate replication of any of our null results producing the opposite sign. The negative result would still be valuable: a program that discovers its metric does not discriminate has learned something a non-discriminating program never can.

### 1.1 Relation to the prior corpus

This report consolidates a writing lineage rather than replacing it. An archived internal monograph line (not published) established the PS/SO/LGD/OME vocabulary, the H1/H2 confirmatory protocol shape, and the negative-control discipline; its metric definitions and unexecuted thresholds are superseded here (Section 3, governed by an internal corpus register). Archived internal notes on system resonance contribute the reducibility-first claim ordering and the eight-component episode certificate (with earlier G4 v0.3 numbers invalidated and replaced by the G4 v0.4 record). Archived instrumentation notes contribute the instrument/reconstruction certificate and paired-frame comparison; earlier observer-bounded control and replication-fidelity notes contribute typed provenance, the authority firewall, and the replication-fidelity framing, with local `PS`/`SO`/`LGD` names distinct from the formal-v1 metrics.

## 2. Observer frames and the observability thesis

**Definition (observer frame).** An observer frame `F` is a declared bundle of observation choices: layer and token selection, feature dictionary or projection, distance and normalization, neighborhood structure, sampling policy, and declared exclusions. Every metric in this program is a property of a frame applied to a system, never a property of the system alone.

**Definition (structural neural observability).** SNO studies whether `F` preserves enough of a neural system's latent geometry to support reliable interpretation, monitoring, reconstruction, and later simulation-only navigation under declared conditions. A frame that preserves structure is *observable*; a frame that destroys it casts a *projection shadow* in which distances, neighborhoods, or topology no longer correspond to the latent object.

**Thesis (bounded).** Frames that preserve more intrinsic structure are more useful: their reconstructions distort less, their diagnostics mislead less, and their downstream decisions fail less often. We hypothesize the stronger coupling — that higher-fidelity frames also support lower-cost, lower-collateral intervention — but that claim remains untested; no intervention-quality measurement has been executed anywhere in this program, and Off-Manifold Energy remains an unimplemented research proposal (Section 3.4).

**Non-goals.** This program does not claim safety certification, medical or biological validity, regulatory sufficiency, production steering, or product readiness. Steering and control proposals are analysis-only behind explicit gates. Visualization surfaces are observer frames, not ground truth.

## 3. The frozen metric contract (formal v1)

The v1.3-alpha line defined PS, SO, LGD, and OME heuristically. Those definitions are superseded by the frozen formal-v1 contract (`protocols/metric_contracts/sno_formal_metrics_v1.json`; `docs/formal-framework.md`), which exists so that two independent implementations must agree on every computational choice before any threshold is discussed.

### 3.1 Frame-indexed representation manifold

For layer `ℓ`, a model produces activations `h_ℓ(x) ∈ R^{d_ℓ}`. A concept `C` is treated as a latent set `M_{C,ℓ} ⊂ R^{d_ℓ}` with intrinsic coordinates — possibly curved, branched, graph-like, or stratified; the linear concept-direction picture is a local approximation, not an axiom. Behavior is geometric in the same sense: for an output set `Y`, behavior lives on a probability simplex with its own metric structure.

### 3.2 Formal-v1 metrics

| Metric | Role | Status |
|---|---|---|
| `PSE_v1` | Projection-shadow error: mean relative discrepancy between frame distances and reference distances under declared scale `α_F` and stabilizer `ε_F` | Frozen; validated software semantics (E1) |
| `PS_v1 = 1 − clip(PSE_v1, 0, 1)` | Projection-shadow fidelity score | Frozen (E1); thresholds remain outside the score and require independent calibration |
| `SO_v1 = MetricFidelity × Coverage × Stability × TopologyPreservation` | Multiplicative structural-observability score; any zero factor zeroes the score | Frozen (E1); "SO" is always qualified against the distinct SOA v1 record family |
| `LGD_v1(F; r)` | Local geodesic distortion: aggregate relative error over local intrinsic-distance pairs within radius `r` | Frozen (E1) |
| `LGDisc_v1` | Directional discrepancy guidance measure; distinct from `LGD_v1` | Frozen (E1) |
| `Spearman_fidelity`, `neighbor_edge_recall` | Rank fidelity and neighborhood-support measures used in the System Resonance formal-v1 target vector | Frozen (E1) |

High `PS_v1`/`SO_v1` establishes software semantics under a declared frame. It does not, by itself, establish measurement validity on model activations; that remains a research hypothesis tested only through the preregistered lines of Section 5.

### 3.3 Supporting geometry and behavior primitives (M2 instrumentation)

- **Persistent homology** (`persistent_homology.py`, E1): deterministic GF(2) Vietoris–Rips persistence for `β_0`/`β_1` with exact bottleneck distance and a known-geometry suite (circle/line/tree/destructive-projection), giving topology a fail-closed positive/control surface.
- **Behavior manifold alignment** (`behavior_manifold.py`, E1): Hellinger and Fisher–Rao distances on behavior distributions, deterministic behavior distance matrices, Isomap geodesics with fail-closed disconnected-graph handling, and `rho_geo` activation/behavior alignment.
- **Analytical B-spline KAN/MFKAN core** (`bspline_mfkan.py`, shared with Orion and DKM): vectorized Cox–de Boor evaluation, true `Z1→Z2` multifidelity structure, basis-credit diagnostics, firing-rate cap, activation-band ablation, Bernoulli objective with additive residual logit `Φ_δ`, nested Platt/isotonic calibration — all diagnostic under the NG-2 gate (Section 5.4).
- **Support-credit diagnostics** (SOA v1, public algorithm contract): per-node support counts, dense-node share, credit concentration, telemetry-blind separation, and control-field summaries for observer-frame comparison.

### 3.4 Off-Manifold Energy (research proposal only)

OME — the path cost of an intervention trajectory relative to a fitted behavior manifold — appears throughout the v1.3 corpus as the fourth metric. It has **no formal-v1 contract and no implementation**. Any sentence in the corpus that treats OME as measured, certifiable, or guaranteed is void under the writing policy; the correct current phrasing is *intervention-quality measurement as an unexecuted research direction*.

## 4. Evidence discipline as infrastructure

The program's central engineering bet is that claim discipline must be executable, not aspirational. The mechanisms:

1. **Frozen JSON contracts.** Every measurement line is a digest-pinned protocol file: splits, seeds, rosters, thresholds, cost policies, exclusions, and unsupported-claim inventories are fixed before any metric value is read.
2. **Split and seed firewalls.** Training, calibration, primary, and replication support are disjoint at the cluster level; prompt-level resampling is prohibited; consumed splits are never refit or rerun under the same contract.
3. **One-shot authorization.** Any execution that touches a model, a held-out split, or a lab payload requires a separate explicit owner authorization consumed once; contracts carry `execution_authorized = false` until that moment, and validators reject self-arming.
4. **Fail-closed abstention.** Missing, tampered, or out-of-contract evidence yields refusal, not inference. Blind spots that cannot be recovered are reported as blind spots.
5. **Negative-result preservation.** Failed gates are retained as first-class artifacts with their fixtures and thresholds intact; retuning after inspection is prohibited.
6. **Cross-stack pin ledger** (`stack_pin_ledger.py`, `stack_pin_ledger_v1.json`): digest-pinned record of which commit of each repository each integration surface was validated against, with deterministic drift detection.
7. **Read-only integration.** OFS reference-only adapters (`REFERENCE_ONLY`, `UPSTREAM_EVIDENCE_NOT_INHERITED`, `NO_AUTHORITY`), the Neural Stratum bridge, and the InvariantComputer `neural-atlas-bundle.v1` import all enforce `VIEW_ONLY` with `Act: DISABLED`; claim rungs above E2 are rejected at import.

## 5. Results to date, with exact ceilings

### 5.1 Synthetic known-geometry line (E2 synthetic only)

- **Stage 2F line/cycle pilot:** the frozen `PS_v1` line/cycle pilot passed its primary split and its independent replication split under the frozen synthetic contract. Ceiling: synthetic sentinel geometry only; closes the pilot it preregistered; says nothing about models.
- **Stage 2G:** metric training passed (`stage2g_metric_training_lock_9d9e7e15…`); calibration **failed** (`stage2g_calibration_lock_d45935d4…`); the v2 redesign's development role failed `FAIL_OPERATIONAL` (`…d3dcb2ca…`, a zero-MAD out-of-distribution instrumentation defect); the v3 successor's development role failed `FAIL_DEVELOPMENT_CHECK` (`…c86e1749…`) with a high-noise LGD collapse-control inversion and a secondary four-case finite-sample OOD overrun. Each failure is preserved with its exact package digest; no role was rerun, refit, or retried.
- **Reading:** the synthetic line has done its job — it exercised the gates hard enough to fail them honestly. The next gate is a payload-free successor-contract decision, not a retry.

### 5.2 System Resonance neural line: G4 v0.4 (E2 exact-roster)

The remediated G4 v0.4 confirmatory run asked whether one frozen 4-to-4 affine-ridge map could predict the ordered layer-24 formal-v1 vector from the layer-12 vector on untouched `EleutherAI/pythia-410m-deduped` groups (snapshot `c4fc8d58…`, 8 files, `1,824,952,788` bytes, digest-attested). The run opened 14 training, 6 calibration, and 6 primary groups; 4 `letters`-family replication groups remain sealed.

- Macro normalized RMSE `0.419148 ≤ 0.50` (selected penalty `1.0`; train-only median/IQR normalizers; unpenalized intercept).
- Both permutation nulls — row and coupled family-block (B=1000, seed 73021) — `p = 0.000999`.
- `4/6` primary groups within `0.50`; structured subgroup (3 groups) `0.604975`; control subgroup `0.233322`; frozen controls `0.643210` (layer persistence), `1.068822` (training mean), `1.278931` (flat-feature ablation); direct replay error `0.0`.
- Cost profile: break-even `46.65` queries; recurring-60 log FLOP gain `+0.099851`; not extrapolated from a primary subset; not a wall-clock, energy, memory, or financial claim.
- Ruling: `confirmatory_pass` with G5 `ELIGIBLE_FOR_SEPARATE_G5_REAUTHORIZATION`.

**Ceiling:** an E2 exact-roster result for one model, query, observer frame, affine family, roster, and cost profile. It is not a stable region, not transfer, not mechanism, not scaling, not allometry, and not resonance. The retained structured-subgroup caveat is carried into every downstream contract verbatim.

**Invalidation record:** G4 v0.3 is permanently invalidated (`LGD == PSE` target duplication `0.530373`; `compass_octants` cross-split prompt-text leakage `0.560841`; combined `0.592664`) and must never be cited as evidence.

### 5.3 G5 fixed-map localization: valid instruments, blocked execution (E1)

The G5 v0.4 preregistration freezes a nine-cell localization question (eight neighboring final-token layer cells plus one non-expanding penultimate-token observer ablation) across the 26 leak-free opened v0.4 groups — 234 planned observations — with the frozen G4 v0.4 map, digest-verified (`coefficient_matrix_sha256 4356cc72…`, `normalizer_sha256 c98aa0ab…`), and mandatory structured-subgroup reporting against all four frozen controls. The producer entrypoint `ng-run-system-resonance-g5-localization` is merged and tested with a fake Pythia-shaped runtime only. The independent consumer execution binding (`systems-resonance` consumer contract) revalidates the design on every call, digest-pins the producer, enumerates four producer-reconciliation items that must close before any execution (record roster 270→234, design identity v0.2→v0.4, retired v0.3 readiness predecessor, authorization arming), and holds every authorization flag false. **No model load, record generation, localization measurement, replication read, atlas admission, or resonance evaluation has occurred.**

### 5.4 Tomographic surrogate observers: NG-2 gate holds (E2 diagnostic)

The NG-2 line compared an analytical B-spline MFKAN surrogate observer against an explicit BCE-trained `TomographicMLPBaseline` on the 120-row Pythia `Z1→Z2` tomographic dataset. Result: MLP `0.983333` primary accuracy / `0.022678` Brier / `0.975000` LOMO / `0.887500` LOFO; MFKAN `0.733333` / `0.213678` / `0.925000` / `0.868750`; the Bernoulli objective with firing-rate cap improves MFKAN LOMO only to `0.958333`. The escalation gate remains `hold_mfkan_as_diagnostic_runner`. Nested Platt/isotonic calibration did not rescue the gap and is preserved as a negative result. The B-spline core is nonetheless shared infrastructure across Neural Geometry, Orion, and DKM as a diagnostic surface with basis-credit telemetry — vocabulary and instrumentation, not evidence of model-neuron interpretability.

### 5.5 Structural Observability algorithms (E1/E2 diagnostic)

SOA v1 publishes the record stack (`FrameRecord`, `MOFRecord`, `RankingRecord`, `CalibrationRecord`, `ShadowRecord`), observation-aware affinity blending, shadow-aware diffusion, paired observer-frame comparison (`compare_observer_frames_v1`), and support-credit reporting. Synthetic 4-way parity diagnostics: Full root MRR `0.8750` vs legacy `0.2307`; partial (root-censored + 25% dropout) `0.6264` vs `0.1080`. Preserved limits: 2D grid localization error `9.65–12.91` cells; `lead_time_mean` `−12.42` to `−13.92` steps. Ceiling: diagnostic conformance on synthetic families; no operational superiority claim.

### 5.6 Cross-stack integration (E1 conformance)

OFS Core hosts removable reference-only adapters (SO legacy and v1, KAN-JSON v1.1/MFKAN receipts, Neural Stratum L3, Spectrography v0.1, Neural Geometry, Systems Resonance G4 v0.4) with adapter-removal proof (767 passed / PASS) and `make check` 820 passed. The Neural Stratum bridge exports sealed SOA v1 MOF/Shadow and Spectrography bundles with an OFS L3 reference-only manifest. InvariantComputer imports the read-only `neural-atlas-bundle.v1` with digest verification, raw-payload marker rejection, E0–E2 claim ceilings, `VIEW_ONLY`, and `Act: DISABLED`. None of these surfaces inherits or promotes upstream evidence; the end-to-end Stratum→OFS→InvariantComputer fixture/tamper test remains an open M2 item. (OFS Core and its runtime remain proprietary and are referenced here only by public conformance contracts.)

## 6. Negative results and nullifications

The program's negative results are load-bearing:

1. **Stage 2E v1 primary** failed one preserving-control case; the frozen primary split was consumed once and not retried.
2. **Stage 2G calibration** failed; v2 development failed operationally; v3 development failed on a genuine high-noise LGD collapse-control inversion plus a secondary four-case OOD overrun. The OOD miss is preserved as a finite-sample adjudication, not edited into a pass.
3. **G6 measurement semantics** nullified the claim that the structural-observability component uniquely prevented clipping-induced false certificates in the double-integrator family: correct censored-interval semantics removed all held-out unsafe passes without the component. The surviving question is calibrated selective prediction under honest uncertainty.
4. **G4 v0.3** invalidated on target duplication and cross-split leakage; all dependent G5 v0.2/v0.3 artifacts permanently retired.
5. **NG-2 MFKAN** fails escalation against an explicit baseline; nested calibration negative.
6. **Reliability-instrumentation v0.15** specification-transmissibility preflight: the current contributor kit is `not_ready` for independent implementation because the upstream normative profile is absent; every outcome abstains with `execution_authorized: false`.

Each item narrowed the program's claims. That narrowing is the evidence that the gates work.

## 7. Falsifiability and evidence boundaries

- We hypothesize that frame fidelity, as measured by the formal-v1 stack, separates preserved structure from destroyed structure better than chance under held-out conditions. **Falsifier:** matched destructive controls passing at the rate of positives under a frozen contract.
- We hypothesize that the G4 v0.4 reducibility pocket is real but narrow. **Falsifier:** on the sealed replication groups — opened exactly once under a future authorized contract — the frozen map fails to beat all frozen controls, or subgroup performance collapses below the control floor.
- We hypothesize that the blocked G5 localization design is executable as preregistered. **Falsifier:** the four reconciliation items cannot be closed without changing the frozen map, roster, or cost policy; in that case the design is abandoned, not amended silently.
- The evidence boundary is: nothing here licenses intervention claims, product claims, scaling claims, or cross-model claims. The program publishes results regardless of outcome, and the negative result would still be valuable because it prunes the search space other laboratories do not have to re-traverse.

## 8. Limitations

1. All positive results are E1 instruments or E2 internal/synthetic results; there is no E3 external benchmark, no E4 independent replication, and no E5 mechanism anywhere in the program.
2. The single model-side positive result (G4 v0.4) covers one model, one query, one frame, one affine family, one roster, and one cost profile, with a structured-subgroup caveat (`0.604975`) and `4/6` group coverage.
3. OME and the observability–intervenability coupling are unimplemented and untested.
4. Persistent-homology and behavior-manifold primitives are validated on known geometry only; their behavior on model activations is untested.
5. The SOA v1 diagnostics are synthetic; the integration surfaces are conformance-only.
6. Several archived prior-corpus documents contain superseded metrics, commercial framing, or prohibited phrasing; they are preserved privately as dated predecessors and governed by an internal corpus register rather than edited in place.

## 9. Future work (M2 line)

1. **G5 v0.4:** close the four producer-reconciliation items by separate reviewed producer changes; only then may a new armed execution protocol, a valid preflight receipt binding absent outside-Git paths, and separate explicit owner one-shot authorization permit the single frozen attempt. Replication groups stay sealed until their own contract.
2. **Wave S3:** additive SOA v1 MOF/Shadow adapter propagation into reliability-instrumentation and fail-closed abstention surfaces in Orion-platform, preserving the v0.8 frozen digests.
3. **End-to-end proof (M2-E2):** Stratum bridge → OFS L3 → InvariantComputer read-only bundle import with digest/tamper tests.
4. **NG-2d:** a preregistered small-support decision run on the Z3 grouped support to pass or retire the MFKAN surrogate line; the gate stays unchanged until that contract exists.
5. **Capacity-jump ladder:** sequential 70M → 160M → 410M adjudication before any larger-model claim; larger models remain blocked behind it.
6. **Independent replication kit (toward E4):** externally authored, digest-bound replication of the G4 v0.4 artifact chain, contingent on the reliability-instrumentation normative-profile gap closing.
7. **M3 definition:** operational product claims remain undefined and unearned; M3 begins only after E3/E4 evidence exists.

## 10. Conclusion

The opening question was whether an observer frame can preserve enough of a neural system's latent geometry to be trusted. The answer, as of 2026-12-25, is narrower than the question: the program can now say, for one frozen frame on one frozen model roster, that a digest-pinned map beat its frozen controls under two permutation nulls with a retained subgroup caveat — and, more importantly, that the surrounding machinery correctly failed, quarantined, and nullified everything that did not meet that standard. The claim this report closes with is therefore not that neural systems are observable, but that observability can be *governed*: measured under contracts that cannot quietly re-arm themselves, with failures kept in the open where they can falsify us.

## References and evidence classes

**Archived internal corpus (not published):** Earlier monographs, scientific drafts, essay series, and theory notes (2026-01 through 2026-09) are retained privately for historical provenance and governed by an internal corpus register.

**Contracts and results (E1/E2; private commit SHAs redacted for public release):** `sno_formal_metrics_v1.json`; Stage 2F/2G known-geometry locks and failure reviews; G4 v0.4 receipt and result review (`systems-resonance` contract); G5 v0.4 preregistration and consumer execution binding (`systems-resonance`); NG-2 MFKAN evaluation docs (2026-12-24); SOA v1 algorithm contracts; OFS reference-only adapter conformance proofs (proprietary runtime); Neural Stratum bridge contract; InvariantComputer read-only bundle import contract; public stack pin ledger (`protocols/governance/stack_pin_ledger_v1.json`).

**External anchors (labeled):** Engels et al. 2024 (circular features; peer-reviewed/preprint lineage per citation audit); Wurgaft et al. 2026, *Manifold Steering Reveals the Shared Geometry of Neural Network Representation and Behavior*, arXiv:2605.05115 (preprint; reported evidence, not independently replicated here); Goodfire, *The World Inside Neural Networks* (2026; official research agenda, lab post); Chung & Abbott 2021 (neural population geometry); Kriegeskorte et al. 2008 (RSA); Kornblith et al. 2019 (CKA); Takens 1981; Sauer, Yorke & Casdagli 1991 (embedology). External anchors motivate the research object; they are not evidence for any internal claim.

---

*Report compiled under the ngw editorial guardrails: closing claim strictly narrower than the opening question; falsifiability phrases retained; no Category A phrasing; negative results preserved.*
