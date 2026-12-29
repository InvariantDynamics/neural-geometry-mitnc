# Structural Neural Observability: Observer Frames, Frozen Metrics, and a Fail-Closed Evidence Platform for Neural Geometry

**Zachary C. Nickens**

Resonance Systems / Invariant Dynamics Holdings LLC

December 28, 2026

> **Manuscript status.** Research article (preprint), version 4.0, superseding version 3.0 (2026-12-28), version 2.0 (2026-12-26), and version 1.0 (2026-12-25). This paper consolidates the prior Neural Geometry writing lineage and supersedes its metric definitions with the frozen formal-v1 contract; see §9.6 and the companion corpus register. Version 3.0 added the Inkling-2-Mini full-model capture and Model Atlas lineage (v1–v4), module-tap/MoE-routing captures, the executed neuron/head capture v3, the M4 OFS scientific bundle and InvariantOS Neural Atlas visualization, the per-token v4/OFS JetStream streaming plan, and the 2026-12-28 scientific-gate and method-alignment reassessment. Version 4.0 adds the implemented position-stratified capture v4 protocol, runtime, guarded capture, and OFS JetStream event stream (payload-free software, fake-runtime validated only; the v4 one-shot is not executed or authorized), the `ofs-runtime` M3/M4 scientific-bundle attestation support and the `observer-frame-system` E1 receipt ceilings for `NeuralFolioCartographyReceiptV1` and `NeuronHeadCaptureReceiptV1`, the InvariantOS Neural Atlas specimen picker, and the terminology alignment to the Inkling four-observable vector. **Evidence ceiling:** E2 (internally controlled or synthetic). No claim in this paper is E3, E4, or E5. **Authority:** `NO_AUTHORITY`; all integration surfaces described are `VIEW_ONLY` with `Act: DISABLED`.

**Keywords:** structural neural observability; observer frames; projection shadow; formal-v1 metric contract; preregistration; fail-closed evaluation; negative results; persistent homology; information geometry; surrogate observers; loop-transformer observer; MLX quantization; neuron/head capture; OFS scientific bundle; Neural Atlas; position-stratified observer frame; OFS JetStream stream; Inkling four-observable vector

---

## Abstract

Interpretability methods observe a neural system through restricted maps — probes, sparse dictionaries, projections, dashboards, and surrogate observers — and each map can distort what it exposes. This paper defines Structural Neural Observability (SNO) as the study of whether an observer frame preserves enough intrinsic metric, topology, density, and neighborhood structure to support reliable interpretation, and presents a frozen metric contract together with an executable evidence discipline for answering that question.

In plain terms: we define scores that tell a reader how much of a neural system's geometry a given view preserves, and we describe the evidence rules that stop a result from being trusted beyond what was measured. We report the program's state as of December 28, 2026. The software implements the frozen formal-v1 metric contract (`PSE_v1` distance error, `PS_v1` bounded preservation score, `SO_v1` four-factor observability score, `LGD_v1` local distortion, `LGDisc_v1` local guidance discordance) and validates its semantics only (evidence stage E1: software conformance, defined in §3.5). On a synthetic known-geometry line, the Stage 2F v2 `PS_v1` pilot passed primary and independent replication (1,152 cases each; minimum margins `0.083187` and `0.087598`; 10,000-resample intervals `[1.0, 1.0]`), while Stage 2G metric training passed, calibration failed, and two successor development roles failed (`FAIL_OPERATIONAL`, `FAIL_DEVELOPMENT_CHECK`) and are preserved. A confirmatory exact-roster run on Pythia-410M (G4 v0.4) predicted layer-24 formal-v1 metrics from layer-12 with macro normalized RMSE `0.419148 ≤ 0.50`, beating three frozen controls and both permutation nulls (`p = 0.000999`, `B = 1000`), while only `4/6` primary groups met tolerance and the structured subgroup scored `0.604975`. Fixed-map localization (G5 v0.6) then classified `7/9` cells as `candidate_fixed_map_neighbor` (`1` predictive-only with negative cost gain, `1` partial/heterogeneous observer-ablation cell), with all 16 conformance checks passing; the consumed v0.4 failure and the no-candidate v0.5 run caused by a metric-basis mismatch are preserved. The same observer pipeline adapted to the MLX-quantized `Inkling-2-Mini-oQ4e-mtp` on the M1 Max passed its nominal G4-style test (`macro_error = 0.392484 ≤ 0.50`; `4/6` groups within tolerance; target-permutation `p = 0.000999`; coupled family-block permutation `p = 0.001998`) and classified `9/9` G5-style cells as `candidate_fixed_map_neighbor`, with a structured-subgroup score of `0.524003` above tolerance. The Inkling run reuses the 26 opened G4 v0.4 prompt groups and leaves the four sealed `letters` replication groups sealed; it is a second exact-roster E2 instance, not a cross-model transfer claim. After that G4/G5 protocol, the same Inkling observer line added a 49-visit full-model capture and Inkling Model Atlas (v1–v4; capture v1 failed and is preserved; v2 published 1,250 measured Inkling four-observable vectors and 24 visit-0 abstentions across 26 groups), module-boundary and MoE-routing captures (26 groups in v1; the 16-prompt long-context family above the 1024-token window in v2, with 285 measured state vectors, 5 abstentions, and 768 routing observations), and a neuron/head-level capture v3 executed on 2026-12-28 (package `inkling2-module-tap-capture-21f3d493-1bb7-4f99-9640-10892fe66053`: 480 aggregate observations, 2,304 attention-head observations, 2,280/2,304 attention-row head observations measured with 24 sliding-window abstentions at a frozen 0.01 tolerance, 12,288 expert-contribution observations, 96 MLP-neuron visit aggregates, determinism 0.0 over 385 tap-visits). The capture is carried by the additive `neuronHeadCapture` section of an M4 OFS scientific bundle validated by the Go and Swift runtimes, and remains E1 aggregate evidence. A 2026-12-28 gate reassessment found that the Inkling four-observable vector includes two formal-contract metrics and two experiment-specific observables, fits its scale on evaluation pairs rather than disjoint calibration support, and that two declared G4/G5 clauses (structured-subgroup superiority and `direct_replay_error`) are not enforced in the analysis code; these are preserved as limitations and were not changed retroactively. Version 4.0 adds the position-stratified capture v4 and OFS JetStream event-stream software (fake-runtime validated only; the v4 one-shot is not executed or authorized) and the M3/M4 OFS attestation and E1 receipt ceilings. A Multi-Fidelity KAN (MFKAN) tomographic surrogate was held and then retired (NG-2d); synthetic diagnostics for Structural Observability Algorithms v1 (SOA v1) reported root MRR `0.8750` versus `0.2307` for the legacy baseline. No claim exceeds E2 (bounded internal synthetic or controlled local-model result); no intervention claim is made; Off-Manifold Energy (OME) is an unimplemented research proposal.

We hypothesize that frame fidelity predicts downstream task utility. Here is what would falsify us: matched destructive controls passing at the rate of positives under a frozen contract. The evidence boundary is explicit, and the negative result would still be valuable because it prunes the space of frames the field must test.

---

## Summary for readers

Most tools that look inside a neural network show a simplified view. A probe asks which direction separates two sets of inputs. A sparse dictionary picks a small number of features. A projection squeezes activations to two dimensions. A dashboard shows a handful of charts. A learned surrogate guesses what a larger computation would find. Each of these is a map, and a map can be useful while still distorting distances, neighbours, or the shape of what it shows.

This paper defines **Structural Neural Observability (SNO)**: how to measure whether a map — we call it an *observer frame* — preserves enough of the structure of what it shows to support the conclusion a reader wants to draw from it. We define five scores, each attached to a declared frame: a mean relative distance error (`PSE_v1`), a bounded preservation score (`PS_v1`), a four-factor observability score (`SO_v1`) that multiplies order agreement, coverage, stability under perturbation, and topology attestation, plus two local measures (`LGD_v1`, `LGDisc_v1`). Every score is frame-relative: there is no frame-free score. We also describe the evidence rules around the scores: calibration on separate data, fail-closed behaviour on missing values, one-shot splits, and preserved failures.

We then report what has actually been shown: the software implements the contract (evidence stage E1, software conformance only), and there are bounded synthetic and controlled local-model results (E2), including exact-roster runs on Pythia-410M and Inkling-2-Mini. We do not claim external benchmark validity (E3), independent replication (E4), causal mechanism (E5), intervention quality, cross-model transfer, or product readiness. The Inkling-2-Mini run uses the same 26 opened prompt groups as the Pythia runs, leaves the four sealed `letters` replication groups unopened, and repeats the pattern of a nominal pass with a structured-subgroup score above tolerance (`0.524003`). The negative results that narrowed these claims are in §8. The 2026-12-27/28 Inkling deep-observation line (full-model capture, module taps, neuron/head capture v3) and its M4 scientific bundle are reported separately in §6.9 and §7.9–§7.13; they remain E1 descriptive aggregates and add no mechanism claim. Version 4.0 adds only software and attestation state (position-stratified capture v4, OFS JetStream event stream, OFS M3/M4 attestation); it adds no scientific claim. Terms and acronyms are collected in the Glossary below.

## Worked example: computing `PSE_v1`, `PS_v1`, and `SO_v1` by hand

Every number below follows the definitions in §4.

Take four points on a line at positions 0, 1, 2, 3. The intrinsic distances $d_M$ over the six unordered pairs (0,1), (0,2), (0,3), (1,2), (1,3), (2,3) are 1, 2, 3, 1, 2, 1. Suppose an observer frame compresses the last gap and reports positions 0, 1, 2, 2.5, so the frame distances $d_F$ are 1, 2, 2.5, 1, 1.5, 0.5. Let the locked scale be $\alpha_F = 1$ (commensurate units) and $\varepsilon_F = 10^{-12}$, computed as $\varepsilon_F = \max(10^{-12}\cdot\operatorname{median}\{d_M>0\}, \operatorname{ulp}(\operatorname{median}\{d_M>0\}))$ with median positive $d_M = 1$.

The per-pair relative errors $|d_M - \alpha_F d_F|/(d_M + \varepsilon_F)$ are $0, 0, 1/6, 0, 1/4, 1/2$. Their mean is $\mathrm{PSE}_{v1} = 11/72 \approx 0.1528$. Then $\mathrm{PS}_{v1} = 1 - \operatorname{clip}(\mathrm{PSE}_{v1}, 0, 1) = 61/72 \approx 0.8472$. $\mathrm{Spearman}(d_M, d_F) = 0.9393$, so $\mathrm{MetricFidelity} = 0.9393$. If all pairs are covered ($\mathrm{Coverage} = 1$), the preregistered perturbation set gives a worst-case $\mathrm{PS}_{v1}$ of 0.8 ($\mathrm{Stability} = 0.8$), and the topology attestation is 1 ($\mathrm{TopologyPreservation} = 1$), then $\mathrm{SO}_{v1} = 0.9393 \times 1 \times 0.8 \times 1 \approx 0.7515$.

Two contrast cases show what each factor is for:

- **Monotone distortion.** $d_M = 1, 2, 3$ and $d_F = 1, 4, 9$: $\mathrm{MetricFidelity} = \mathrm{Spearman} = 1$, but $\mathrm{PSE}_{v1} = (0 + 1 + 2)/3 = 1$, $\mathrm{PS}_{v1} = 0$, so $\mathrm{SO}_{v1} = 0$. The rank factor does not see monotone distortion; the magnitude error is caught by `PSE_v1` and `PS_v1`.
- **Duplicate pair.** Ten pairs, nine exact, one with $d_M = 0$ and $d_F = 0.01$ while the median positive $d_M$ is 1, so $\varepsilon_F = 10^{-12}$. $\mathrm{PSE}_{v1} = (1/10)(0.01/10^{-12}) = 10^{9}$, $\mathrm{PS}_{v1} = 0$. A frame that separates two points that are identical in the intrinsic geometry has no finite relative error; §4.2 states this policy explicitly.

## The observer-frame stack in one page

SNO v4.0 is one layer of a larger measurement stack. The layers below are named so that a reader can find each component; §6.6 describes the integration surfaces, and all of them are conformance-only: they are `VIEW_ONLY` with `Act: DISABLED`, carry `NO_AUTHORITY`, and inherit no evidence from another repository.

| Layer | What it is | What SNO v4.0 uses from it | Authority |
|---|---|---|---|
| `neural-geometry` | Formal framework, frozen metric contract, validators, G4/G5/NG-2 protocols, and the Inkling-2-Mini observer, guarded runner, and analysis | The definitions, the contract, and the two model-side experiment protocols | research artifact |
| `structural-observability-algorithms` (SOA v1) | Record stack `FrameRecord → MOFRecord → RankingRecord → CalibrationRecord → ShadowRecord → ControlReport`; paired frame comparison (`compare_observer_frames_v1`); partial-observability regimes; support-credit diagnostics | Partial-observation context and record layer | `NO_AUTHORITY` |
| `observer-frame-system` (OFS) | Contract and conformance system for observer-relative knowledge; record families; multiworld dispositions `ACT` / `ABSTAIN` / `LOCAL_ONLY` / `EXPAND_APERTURE` | Frame, missingness, time-window and uncertainty context | `NO_AUTHORITY` |
| `distributed-knowledge-mesh` (DKM) | Real-time mesh: `edge-agent-python`, `stitcher-go`, `evaluator-go`, `inference-python`, `patch-trainer`, `mig-go`, `visualizer-web` | Real-time scanline context | runtime service |
| `orion-cartography-suite` | Historical cartography ("orion") of observability curvature and stress | Context | runtime service |
| `neural-stratum` | Sealed SOA v1 MOF/Shadow and Spectrography bundles with an OFS reference-only manifest | Bundle export | `NO_AUTHORITY` |
| `invariantcomputer` | Read-only SHA-256-verified import of `neural-atlas-bundle.v1`; admits E0–E2 claim rungs only | Evidence ceiling enforcement | `VIEW_ONLY`, `NO_AUTHORITY` |
| `reliability-instrumentation` | SOA v1 MOF adapter; structural ablation reports with `telemetry_blind_nodes`, `shadow_gap_detected`, `telemetry_observability` | Telemetry-side observability | `NO_AUTHORITY` |
| `oMLX 0.8.9` / MLX 0.32.5 | Apple-silicon inference runtime for the Inkling-2-Mini observer; the oMLX Inkling2 patch files are bound by SHA-256 in the contract | Hidden-state capture (`capture_layer_ids`) and `Model.forward` | host runtime |

## Reading guide

| If you want to know... | Read | Evidence stage |
|---|---|---|
| What problem is this about? | Abstract; Summary for readers; §1; §3.2–3.4 | definition |
| What are the scores and how are they computed? | §4.2–4.4; Worked example | E1 software semantics |
| How do you decide what may be claimed? | §3.5 (E0–E5); §5; §8 | method |
| What was tested and what happened? | §6; §7; §7.14 | E1/E2 |
| What is not claimed? | §1 "What this paper does not claim"; §9.2; §10 | — |
| What would change the conclusion? | §11 | — |
| What is the software stack? | §6.6; "The observer-frame stack in one page" | E1 conformance |
| What failed? | §8 (N1–N13) | E2 negative |
| What was the second-model result? | §6.8; §7.5; §7.14 | E2 (exact-roster) |
| What did the deeper Inkling taps capture? | §6.9; §7.9–§7.12; §8 | E1 (descriptive) |
| What is the v4 software and attestation state? | §6.9; §7.13; §10 | E1 (software) |

## Glossary

| Term | Meaning |
|---|---|
| Observer frame $F$ | Declared viewing instrument: layer or state surface $\ell$, token or state index $\tau$, input distribution $D$, projection or measurement operator $\pi$, metric contract $d$, sampling measure $\mu$, allowed intervention family $I$ (§3.2). |
| Latent geometry | Structure of a concept inside the model (points, distances, neighbours) before it is observed (§3.1). |
| Projection shadow | Distortion a frame casts when distances, neighbourhoods, density or topology in the frame no longer correspond to the latent object (§3.4). |
| Structural Neural Observability (SNO) | The property of an observer frame $F$ that its declared formal-v1 measurements remain admissible under the frame's preregistered supports, perturbations and fail-closed conditions; also the name of the program (§3.4). |
| Formal-v1 metric contract | The frozen definitions and validation rules `sno.formal_metrics.v1` for `PSE_v1`, `PS_v1`, `SO_v1`, `LGD_v1`, `LGDisc_v1` (§4). |
| `PSE_v1` | Projection Shadow Error: mean relative distance error $\lvert d_M - \alpha_F d_F\rvert/(d_M + \varepsilon_F)$ over evaluation pairs; lower is better; range $[0, +\infty)$. |
| `PS_v1` | Projection Shadow score: $1 - \operatorname{clip}(\mathrm{PSE}_{v1}, 0, 1)$; higher is better; $[0,1]$. |
| `SO_v1` | Structural Observability score: MetricFidelity × Coverage × Stability × TopologyPreservation; all four factors required; $[0,1]$. |
| MetricFidelity | $\max(0, \operatorname{Spearman}(d_M, \alpha_F d_F))$. |
| Coverage | Measure of observed target support divided by measure of declared target support. |
| Stability | $\min_{q \in Q_F} \mathrm{PS}_{v1}(F_q)$ over the preregistered frame set $Q_F$, which contains the base frame. |
| TopologyPreservation | Binary result of a preregistered external topology adapter attestation. |
| `LGD_v1` | Local Geodesic Distortion: mean relative distance error over pairs with $d_M \le$ local radius, including zero-distance pairs. |
| `LGDisc_v1` | Local Guidance Discordance: $1 - \lVert \bar{u}(x)\rVert^2$ where $\bar{u}$ is the mean of $K \ge 2$ unit guidance vectors. |
| $\alpha_F$ | Locked scale factor, fitted on disjoint calibration support: $\sum_{C_F} d_M d_F / \sum_{C_F} d_F^2$. |
| $\varepsilon_F$ | Denominator floor: $\max(10^{-12}\cdot\operatorname{median}\{d_M>0 \text{ on } S_F\}, \operatorname{ulp}(\operatorname{median}\{d_M>0 \text{ on } S_F\}))$. |
| Calibration support $C_F$ | Pairs used only to fit $\alpha_F$; disjoint from evaluation pairs. |
| Evaluation support $S_F$ | Preregistered unordered pairs on which `PSE_v1` and `LGD_v1` are computed. |
| E0–E5 | Evidence stages: E0 theory or definition; E1 software conformance; E2 bounded internal synthetic or controlled local-model result; E3 external benchmark; E4 independent replication; E5 causal mechanism (§3.5). |
| Fail-closed | Missing, nonfinite or out-of-contract input yields refusal, not inference. |
| One-shot authorization | A held-out split or model-touching execution is authorized once and consumed; no rerun under the same contract. |
| Split and seed firewall | Disjoint prompt, split and seed reservations prevent leakage across training, calibration, primary and replication roles. |
| Claim rung | The evidence stage a downstream artifact is allowed to claim; adapters cannot inherit a higher rung. |
| `NO_AUTHORITY`, `VIEW_ONLY` | Integration surfaces carry no action authority and read data only (`Act: DISABLED`). |
| Receipt, digest | Content-bound record with SHA-256 hashes; integrity binding, not a cryptographic signature. |
| Stage 2E / 2F / 2G | Synthetic known-geometry line protocols; 2F v2 passed primary and replication; 2G calibration and two successor development roles failed and are preserved. |
| G4 v0.4 | Exact-roster confirmatory run on Pythia-410M: layer-12 formal-v1 vector predicted layer-24 formal-v1 vector; macro normalized RMSE `0.419148 ≤ 0.50`. |
| G5 v0.4 / v0.5 | Earlier versions of G5 fixed-map localization. v0.4 was consumed and failed on distance-unit pair-count validation; v0.5 completed with zero candidate cells because record generation used the legacy G3R v0 proxy vector instead of the formal-v1 vector. Both are preserved and no-retry. |
| G5 v0.6 | Fixed-map localization on the frozen G4 v0.4 map (Pythia-410M): 7 of 9 cells classified `candidate_fixed_map_neighbor`; 1 predictive-only (negative cost gain); 1 partial/heterogeneous observer-ablation cell; all 16 conformance checks passed. |
| G4-style / G5-style (Inkling) | Nominal visit-24 → visit-48 affine-ridge confirmatory test and nine-cell localization on the doubled 48-visit grid of Inkling-2-Mini. |
| `candidate_fixed_map_neighbor` | G5-style cell classification when the predictive gate (macro error ≤ `0.50`, at least `4/6` groups within `0.50`, candidate beats all four controls, direct replay error ≤ `1e-4`) and the cost gate (`shortcut_gain > 0`) both pass. |
| Visit | Index in the Inkling-2-Mini loop schedule: `0..47` are layer visits (partial block sum entering the visit), and `48` is the final-norm readout. Visits `6`, `18`, and `30` capture the same prelude state. |
| Inkling-2-Mini | `Inkling-2-Mini-oQ4e-mtp` (base `thinkingmachines/Inkling-2-Mini`), an oQ4e MLX-quantized looped multimodal mixture-of-experts on the M1 Max: 26.389B total / 3.4B active parameters, 24 layers, `hidden_size = 2304`, 48 layer visits (6 prelude + 3×12 loop core + 6 coda) plus the final readout at index 48, 15 checkpoint files, `16,873,811,514` bytes. The adapted Inkling four-observable observer run passed the nominal G4-style gate and classified 9/9 G5-style cells as candidates. |
| NG-2 / NG-2d | Tomographic surrogate comparison; the MFKAN candidate was held and then retired. |
| G6 | Double-integrator measurement-semantics kill test; nullified the unique-observability claim (N5). |
| H1–H6 | Falsifiable hypotheses in §11. |
| MFKAN | Multi-Fidelity KAN; analytical B-spline surrogate observer candidate. |
| SOA v1 | Structural Observability Algorithms v1: record stack, paired frame comparison, partial-observability regimes, support-credit diagnostics. |
| OFS | Observer Frame System: contract and conformance system for observer-relative knowledge. |
| MOF | Mutual Observability Field (SOA record family). |
| `FrameRecord`, `MOFRecord`, `RankingRecord`, `CalibrationRecord`, `ShadowRecord` | SOA v1 record family (§6.5). |
| Neural Stratum | Bundle exporter for SOA v1 MOF/Shadow and Spectrography artifacts with OFS reference-only manifests. |
| InvariantComputer | Read-only importer of `neural-atlas-bundle.v1`; E0–E2 claim rungs only. |
| DKM | Distributed Knowledge Mesh: real-time topology and telemetry mesh. |
| Orion | Historical cartography of observability over a completed time window; DKM is the real-time scanline. |
| `R1.3` | Historical replay referenced in N5 (§8); described in the same protocol document as footnote 68. |
| `OME` | Off-Manifold Energy; unimplemented research proposal (§4.7). |
| Pythia-410M | `EleutherAI/pythia-410m-deduped`, the model used for G4 v0.4 and G5 v0.6. |
| Full-model capture | 49-visit (`0..47` layer visits plus visit-`48` final-norm readout) aggregate Inkling four-observable capture of one prompt set per group; v2 executed on 26 groups with 1,250 measured vectors and 24 visit-0 abstentions. |
| Module tap | In-memory, reversible overlay capturing `visit_entry`, `post_attention`, and `post_mlp` partial-block states without modifying oMLX patch files. |
| MoE routing tap | Final-token top-8-of-128 expert selection counts, shares, router weights, and entropy per layer visit. |
| Neuron/head capture v3 | Final-token aggregate capture of per-head attention summaries, per-expert MoE contributions, final-token attention-row summaries with weighted-value equivalence checks, and routed-expert MLP neuron activations. |
| Attention-row equivalence | Absolute difference between the recomputed weighted value sum and the captured attention output; frozen tolerance `0.01`; failures are recorded as `ABSTAIN_ATTENTION_ROW_EQUIVALENCE_FAILED`, never substituted. |
| Inkling four-observable vector | `[PSE_v1, Spearman_fidelity, LGD_v1, neighbor_edge_recall]`; only `PSE_v1` and `LGD_v1` are defined in `sno_formal_metrics_v1.json`; `Spearman_fidelity` and `neighbor_edge_recall` are experiment-specific. The v4 capture protocol names it `metric_basis_name = "inkling_four_observable_vector_v1"` with `formal_metric_contract_components = [PSE_v1, LGD_v1]`, `experiment_specific_components = [Spearman_fidelity, neighbor_edge_recall]`, and `formal_metric_contract_metrics_not_computed = [PS_v1, SO_v1, LGDisc_v1]`. |
| M4 OFS scientific bundle | Additive `neuronHeadCapture` section (proto field `20`) under digest profile `OFS_BUNDLE_DIGEST_V1_M4_NEURON_HEAD`; validated by the Go runtime and Swift `ICWorkspace`, canonical manifest `c5d0f5ce…7a01`. The `ofs-runtime` attestor supports the M1, M2, M3 folio, and M4 neuron/head profiles and their receipt types (`proprietary-ref`). |
| InvariantOS Neural Atlas | Read-only prototype in `worldset-os` rendering the M4 scientific bundle, its folio spine, the per-visit neuron/head profile and 48-visit metric film strip, and (commit `tier2-private-ref`) a specimen picker over the M4 bundle spine, the Model Atlas v4 and v3 folio spines, the neuron/head capture v3 view, and the synthetic 3-tap probe. |
| Position stratum | Any of the 11 implemented v4 position groups per visit: 8 equal-width bins plus early label prefix, sliding-window boundary, and final token. |
| OFS JetStream event stream | Bounded-queue (`maxsize = 64`, `5.0 s` backpressure timeout, `ABORT_CAPTURE_FAIL_CLOSED`), background-published OFS JetStream event per (prompt, visit) (`768` events) under the v4 protocol; subject `ofs.{environmentId}.{tenantId}.events.{eventType.lower()}`, stream `OFS_{ENVIRONMENT}_{TENANT}`, `Nats-Msg-Id = eventId`, JetStream ack, event-chain SHA-256 receipt. Software implemented; not executed. |

---

## 1. Introduction

A line is not a circle. A linear probe that reports high variance explained on a cyclic concept has not recovered the circle; it has measured the shadow its own projection casts.[^1] The same caution applies to every instrument that reads a neural network: a probe, a sparse dictionary, a two-dimensional projection, a dashboard, or a learned surrogate observer is a map from an internal state to a representation that a person or a downstream algorithm then treats as structure. We call that map an *observer frame* and the distortion it introduces a *projection shadow*.

Neural geometry has supplied the motivating object. Goodfire frames the agenda as studying curved internal structures that mirror conceptual structure in the world;[^2] Wurgaft et al. report, in preprint form, that interventions following a fitted activation manifold produce more natural behavior trajectories than straight-line steering on selected cyclic, sequential, graph-like, and physical-dynamics tasks;[^3] Engels et al. show that features can be branching or nonlinear rather than pure directions;[^4] Feucht et al. report a base-10 computational module inside Llama for cyclic addition;[^5] and sparse-autoencoder work shows both the value and the fragmentation risk of dictionary views of activation space.[^6] These works motivate the object of study. They do not answer the observability question: *for a given frame, task, and budget, how much of the latent structure survives observation, and what does the surviving structure license?*

Structural Neural Observability (SNO) treats that question as a measurement problem with an evidence problem attached. The measurement problem is to define frame-relative fidelity metrics that can fail: computable, directionally explicit, unit-declared, calibratable only on disjoint support, and impossible to pass by omission. The evidence problem is to prevent every downstream surface — dashboard, surrogate, certificate, or integration adapter — from outrunning the evidence that produced it. We hypothesize that observability and intervenability are coupled properties of concept manifolds, so that frames preserving more intrinsic structure will support lower-cost, lower-collateral intervention. This paper does not establish that coupling: no intervention-quality measurement has been executed in this program, and Off-Manifold Energy (OME) has no formal-v1 contract and no implementation.

**Contributions.** The paper makes eight contributions, each with an explicit evidence stage:

- **C1 (E1) — A frozen formal-v1 metric contract.** We define `PSE_v1`, `PS_v1`, `SO_v1`, `LGD_v1`, and `LGDisc_v1` with unit declarations, disjoint calibration support, fail-closed input policy, and thresholds kept outside the scores (§4). The contract is frozen in `protocols/metric_contracts/sno_formal_metrics_v1.json` and validated as software semantics only.
- **C2 (E1) — Evidence discipline as executable infrastructure.** We describe the mechanisms that make claim limits enforceable: digest-pinned JSON contracts, split and seed firewalls, one-shot authorization, fail-closed abstention, mandatory preservation of negative results, a cross-stack pin ledger, and read-only integration adapters that cannot inherit upstream evidence (§5).
- **C3 (E2, synthetic) — A known-geometry synthetic line that both passes and fails honestly.** Stage 2F v2 closed the line/cycle `PS_v1` pilot through independent synthetic replication, while Stage 2G's calibration and two successor development roles failed under frozen contracts and are preserved without retuning (§7.2, §8).
- **C4 (E2) — An exact-roster confirmatory reducibility result on Pythia-410M.** On `EleutherAI/pythia-410m-deduped`, a frozen 4-to-4 affine-ridge map predicted four formal-v1 layer-24 metrics from layer-12 with macro normalized RMSE `0.419148 ≤ 0.50`, beating every frozen control and both permutation nulls, with a retained structured-subgroup caveat (`0.604975`) and `4/6` per-group coverage (§7.3).
- **C5 (E2) — Fixed-map localization on Pythia-410M.** Under the frozen G4 v0.4 map, the G5 v0.6 one-shot classified `7/9` cells `candidate_fixed_map_neighbor` (candidate macro error `0.277675` to `0.422752`; 1 predictive-only cell with negative cost gain; 1 partial/heterogeneous observer-ablation cell; all 16 conformance checks passing), while preserving the consumed v0.4 failure and the no-candidate v0.5 metric-basis mismatch as no-retry predecessors (§7.4).
- **C6 (E2) — A second-model exact-roster adaptation on Inkling-2-Mini.** The Inkling four-observable observer pipeline adapted to the MLX-quantized `Inkling-2-Mini-oQ4e-mtp` on the M1 Max passed its nominal G4-style test (visit 24 → visit 48; macro error `0.392484 ≤ 0.50`; `4/6` groups within tolerance; target-permutation `p = 0.000999`; coupled family-block permutation `p = 0.001998`) and classified `9/9` G5-style cells `candidate_fixed_map_neighbor`; the v2 package was accepted by exact deterministic replay on the M1 Max, the v1 package is preserved after an analysis defect, and the four sealed `letters` replication groups remain sealed (§7.5).
- **C7 (E1/E2, diagnostic) — A set of instruments and diagnostic surfaces.** The MFKAN tomographic surrogate was held and then retired pending Z3-scale preregistration (NG-2d); SOA v1 synthetic diagnostics and a cross-stack Stratum→OFS→InvariantComputer chain proof establish instrument behavior without model evidence (§7.6–§7.8).
- **C8 (E2, negative) — An explicit negative-results register.** G6 nullified the claim that structural observability uniquely prevents clipping-induced false certificates; G4 v0.3 was permanently invalidated on target duplication and cross-split leakage; specification-transmissibility v0.15 is `not_ready`; the consumed G5 v0.4 failure, the G5 v0.5 metric-basis mismatch, and the Inkling v1 coupled-null implementation defect are preserved as no-retry records; these are reported as findings, not footnotes (§8).

**What this paper does not claim.** It does not claim external benchmark validity (E3), independent replication (E4), or mechanism (E5). It does not claim steering or intervention quality, cross-model transfer, scaling or allometry, a resonance episode, or product readiness. The evidence boundary is stated in §9.2 and §11; here is what would falsify us: matched destructive controls passing at the rate of positives under a frozen contract, or the sealed replication groups (opened once under a future contract) failing to reproduce a control-beating result. The Inkling-2-Mini result is a second exact-roster fit on the same 26 opened prompt groups, not a transfer of the Pythia map.

**Relation to the prior corpus.** This paper is the consolidated research article derived from the SNO program's writing corpus. It supersedes the legacy `PS`/`SO`/`LGD`/`OME` definitions of the v1.3-alpha monograph line with the formal-v1 contract, adopts the eight-component system-resonance episode vocabulary, and preserves the earlier manuscripts as dated predecessors with dated evidence-status banners rather than editing them in place.[^7]

**Outline.** §2 reviews related work. §3 formalizes observer frames, structural neural observability, and the evidence ladder. §4 states the formal-v1 metric contract. §5 describes the evidence discipline as methodology. §6 describes each experimental system and protocol. §7 reports results with exact ceilings. §8 lists negative results and nullifications. §9 discusses validity, §10 limitations, §11 falsifiability and planned tests, and §12 concludes.


---

## 2. Background and Related Work

### 2.1 Interpretability instruments as observer frames

The modern interpretability toolkit is a family of observation operators. Concept activation vectors score a concept's influence on a classifier;[^8] the linear representation hypothesis formalizes when concepts behave as directions and makes the dependence on an inner product explicit;[^9] activation addition and representation engineering intervene along estimated directions;[^10] sparse autoencoders decompose activations into overcomplete dictionaries motivated by superposition;[^11] dimensionality reductions such as UMAP produce readable projections that are not metric-preserving by construction.[^12] Each method is useful and each is a frame: its output depends on a layer, a token position, a prompt distribution, a projection or dictionary, a distance or normalization, and a sampling measure. The literature generally reports the output of the frame, not the fidelity of the frame. SNO turns that fidelity into the measured object.

### 2.2 Neural geometry and manifold steering

The neural-geometry research agenda proposes that models learn curved internal structures that mirror conceptual structure, with cyclic concepts (days, months), physical-dynamics worlds, and biological domains as examples.[^13] The manifold-steering work reports that following a fitted activation manifold yields better behavior trajectories than Euclidean interpolation on selected tasks and argues for "finding the right geometry" rather than "finding the right direction."[^14] Related results show that features can branch and curve,[^15] and that cyclic arithmetic can reuse circular Fourier features in a computational module distinct from the native concept period.[^16] More recent work hypothesizes that manifold structure determines sparse-autoencoder scaling.[^17] These are the external anchors for our problem statement; they are not evidence about SNO, and the cluster of 2026 Goodfire-affiliated preprints and posts should be treated as one related research line rather than independent corroboration.

### 2.3 Representation comparison and metric geometry

Comparing two representations has a mature methodological lineage: representational similarity analysis (RSA) compares pairwise dissimilarity matrices;[^18] centered kernel alignment (CKA) compares kernel matrices and their invariances;[^19] neural population geometry connects such comparisons to biological and artificial network analysis;[^20] Isomap estimates intrinsic geodesic distances by graph shortest paths;[^21] and diffusion maps define multiscale diffusion geometries.[^22] In probability space, Hellinger/Bhattacharyya distances and the information-geometric framework supply the geometry of behavior distributions.[^23] These works make geometry measurable; they do not define a frame-relative fidelity error with a disjoint calibration scale, a fail-closed admission policy, or a bounded multiplicative score whose components are all required.

### 2.4 Topological data analysis

Persistent homology summarizes the multiscale topology of a filtered space with Betti-number persistence diagrams;[^24] the standard algorithms, stability theory, and applications to data are well established,[^25] and topological summaries such as Mapper provide complementary views.[^26] Topology is attractive for observer-frame work because it can detect a frame that preserves all pairwise distances locally while changing connectivity globally. It is also easy to over-interpret: any finite sample produces bars, so a topological claim needs known-geometry positives, destructive controls, and explicit filtration choices. The persistent-homology module used here is a deterministic GF(2) Vietoris–Rips implementation for `β_0`/`β_1` with exact bottleneck distance and a known-geometry suite.

### 2.5 Behavior geometry and information geometry

Because model outputs are distributions over tokens or choices, behavior lives on a probability simplex rather than in Euclidean space. Hellinger and Fisher–Rao distances are the natural declared metrics for behavior distributions;[^27] KL divergence is a further divergence on the same space.[^28] A frame that preserves activation distances but not behavior distances would mislead any intervention that targets behavior. SNO therefore treats activation geometry and behavior geometry as two manifolds linked by the behavior map, and measures their alignment separately (the `rho_geo` diagnostic described in §4.6).

### 2.6 Calibration, selective prediction, and surrogate observers

Whenever a learned observer is used to predict structural diagnostics, the calibration and selective-prediction literature applies: modern neural networks are often miscalibrated;[^29] abstention is a first-class action with risk/coverage trade-offs;[^30] and Platt scaling or isotonic calibration are the standard post-hoc baselines.[^31] This program has learned the same lesson the hard way: a surrogate observer that cannot be calibrated on held-out frames should not be admitted, and an explicit simple baseline can beat a more sophisticated architecture (see §7.6).

### 2.7 Dynamical-systems embedding and causal abstraction

Two neighboring traditions clarify what observability is and is not. Embedology shows when a delay coordinate map preserves dynamical structure up to diffeomorphism,[^32] which is the classical ancestor of "does the observed shadow recover the object?" Causal abstraction formalizes when a high-level causal model is faithfully represented by a low-level one.[^33] SNO is neither a dynamical-embedding theorem nor a causal-discovery program: it is an empirical measurement discipline for the fidelity of declared interpretability frames, and it treats causal mechanism as a downstream question that only validated maps can pose.

### 2.8 Steering reliability and the ordering of intervention

Activation-steering methods have become common,[^34] and reliability studies show that steering effects vary substantially across models, tasks, and settings.[^35] That empirical record is the reason this program places intervention claims strictly downstream of structural observability: a steering path over a map whose fidelity is unmeasured has no claim to make about collateral effects. SNO's ordering is navigation-before-intervention: first establish which regions of which frame are faithful, then ask what movement along them costs.

### 2.9 Positioning of this work

SNO differs from causal-chain interpretability in its primary target. Causal-chain work asks which internal mechanism causes a behavior and how to patch, ablate, or steer it. SNO asks whether the map from latent geometry to an observable representation preserves enough metric, topology, density, and neighborhood structure for monitoring, guardrails, and later intervention design to be meaningful at all. It is also distinct from pure representation-similarity work: the scores are framed as an auditable contract with fail-closed admission, disjoint calibration, and an evidence ladder that prohibits inheriting conclusions across repositories or evidence stages.


---

## 3. Problem Formulation and Definitions

### 3.1 Notation

Let a model process input $x$ and produce an activation vector at layer $\ell$, $h_\ell(x) \in \mathbb{R}^{d_\ell}$. A concept $C$ is treated as a latent set $M_{C,\ell} \subset \mathbb{R}^{d_\ell}$ with intrinsic coordinates $z \in Z_C$ and an embedding $\phi_h : Z_C \to M_{C,\ell}$. Behavior is a distribution over a task-relevant output set $Y = \{y_1, \dots, y_k\}$, $p(y \mid x) \in \Delta^k$, on the probability simplex $\Delta^k$. Distances on behavior use a declared probability geometry (Hellinger or Fisher–Rao) rather than raw Euclidean distance over logits by default.

### 3.2 Observer frames

**Definition 1 (Observer frame).** An observer frame is a tuple
$$
F = (\ell,\ \tau,\ D,\ \pi,\ d,\ \mu,\ I),
$$
where $\ell$ is the layer or state surface, $\tau$ the token position or state index, $D$ the prompt/input/trace distribution, $\pi$ the projection or measurement operator, $d$ the declared metric contract, $\mu$ the sampling or density measure, and $I$ the allowed intervention family. Every SNO artifact is indexed by its frame; no SNO artifact is valid without its frame declaration.[^36]

A frame induces a frame-indexed estimate $M^{(F)}_{\ell,C}$ of the latent set. The frame's output is not the latent object; it is the object as seen through $F$. (See Endnote A on the term "observability" across fields.)

### 3.3 Frame-indexed representation and behavior manifolds

Two geometries are observed for the same concept: the activation-side embedding $\phi_h : Z_C \to M_h \subset \mathbb{R}^{d_\ell}$ and the behavior-side embedding $\phi_y : Z_C \to M_y \subset \Delta^k$. The empirical correspondence question is whether intrinsic distances align,
$$
d_{M_h}\bigl(\phi_h(z_i), \phi_h(z_j)\bigr) \approx \lambda \, d_{M_y}\bigl(\phi_y(z_i), \phi_y(z_j)\bigr),
$$
for some constant $\lambda$. Goodfire reports approximate alignment on selected tasks;[^37] SNO asks which observer frames preserve that alignment and where they do not.

### 3.4 Structural neural observability and projection shadows

**Definition 2 (Projection shadow).** An observer frame casts a *projection shadow* when distances, neighborhoods, density, or topology in the frame no longer correspond to the latent object under the frame's declared comparison metric.

**Definition 3 (Structural neural observability).** *Structural neural observability* is the property of an observer frame $F$ that its declared formal-v1 measurements (§4) remain admissible under the frame's preregistered supports, perturbations, and fail-closed conditions. A frame is structurally observable for a system and task to the extent that its metrics are high under a valid contract; it is not "true" or "false" in isolation.

### 3.5 Evidence stages

**Definition 4 (Evidence stages).** Every claim in this program carries one of the following stages, and no result may inherit a higher stage from another repository, another split, or another artifact (see Endnote D):[^38]

| Stage | Meaning |
|---|---|
| E0 | Theory, definition, or unexecuted hypothesis. |
| E1 | Software conformance, schema validation, deterministic sentinel generator, or preflight runner without scientific payload claims. |
| E2 | Bounded internal synthetic or controlled local-model result under a frozen protocol. |
| E3 | Externally relevant domain or benchmark validation. |
| E4 | Independent replication. |
| E5 | Causal mechanism. |

### 3.6 Research questions

| ID | Research question | Where answered |
|---|---|---|
| RQ1 | Does the formal-v1 contract have deterministic, fail-closed software semantics? | §4.8, §7.1 |
| RQ2 | Does the `PS_v1` decision rule separate preserved from destructive known geometry under a frozen synthetic protocol? | §6.1, §7.2 |
| RQ3 | Does a frozen frame's layer-12 formal-v1 vector predict its layer-24 formal-v1 vector on an exact opened roster? | §6.2, §7.3 |
| RQ4 | Is the frozen fixed-map localization design executable without refitting, and where does the map localize across cells? | §6.3, §7.4 |
| RQ5 | Does the Inkling four-observable G4/G5 observer pipeline adapt to a second model family (Inkling-2-Mini on the M1 Max) under a frozen protocol? | §6.8, §7.5 |
| RQ6 | Does an analytical B-spline MFKAN surrogate observer beat an explicit MLP baseline on tomographic diagnostic labels? | §6.4, §7.6 |
| RQ7 | Do SOA v1 partial-observability and topology diagnostics behave as declared on synthetic data? | §6.5, §7.7 |
| RQ8 | Do the cross-stack integration surfaces carry data read-only without inheriting evidence? | §6.6, §7.8 |
| RQ9 | What does the 49-visit full-model capture and Inkling Model Atlas publish? | §6.9, §7.9 |
| RQ10 | What do the module-tap and MoE-routing captures observe? | §6.9, §7.10 |
| RQ11 | What did the neuron/head capture v3 observe? | §6.9, §7.11 |
| RQ12 | What did the 2026-12-28 scientific gate and method-alignment reassessment find? | §7.12 |
| RQ13 | Is the position-stratified capture v4, OFS JetStream event stream, and OFS M3/M4 attestation software implemented, and what does it validate? | §6.9, §7.13 |

### 3.7 Scope and non-goals

This paper does not claim safety qualification, medical or biological validity, regulatory sufficiency, production steering, or product readiness. Steering and control proposals are analysis-only behind explicit gates. Visualization and dashboard surfaces are observer frames, not ground truth. Any statement about causality or intervention is out of scope until the structural map is validated and a separate intervention contract exists.


---

## 4. The Frozen Formal-v1 Metric Contract

The v1.3-alpha line defined `PS`, `SO`, `LGD`, and `OME` heuristically. Those definitions are superseded by the frozen formal-v1 contract in `protocols/metric_contracts/sno_formal_metrics_v1.json` and `docs/formal-framework.md`.[^39] The protocol declares `metric_schema_version: sno.formal_metrics.v1`, `protocol_id: sno_formal_metrics_v1_reference_contract`, `claim_classification: formal_metric_implementation_not_sno_validity`, `evidence_class: FORMAL_METRIC_IMPLEMENTATION_CONTRACT`, `scientific_claim_ready: false`, and `raw_payloads_required: false`.

### 4.1 Design principles

1. **Frame index.** Every score is written $M(F)$ for a declared frame $F$. There is no frame-free score.
2. **Declared units.** The intrinsic distance $d_M$ has a declared metric and unit $(m_M, U_M)$ and the frame distance $d_F$ has its own $(m_F, U_F)$. When units are not commensurate, the scale $\alpha_F$ has unit $U_M/U_F$ and must be locked on a named, disjoint calibration support $C_F$. The scale policy fixes `calibration_evaluation_pair_overlap: must_equal_zero`, `evaluation_support_scale_fitting: forbidden`, `commensurate_units: alpha_equals_one`, and `commensurate_calibration_support: must_be_empty`.
3. **Fail-closed support.** `complete_case_deletion: false`, `imputation: false`, and `missing_or_nonfinite_value_policy: fail_closed`. The pair weighting is `uniform_over_preregistered_unordered_evaluation_pairs`. Evaluation, calibration, coverage, stability, and guidance supports are each bound by named membership and canonical SHA-256.
4. **Thresholds outside the score.** The protocol's uncertainty policy is `claim_thresholds: not_defined_in_stage0`, `required_next_validation: held_out_resampling_and_replication_in_stage2`, and `stage0_output: point_estimate_with_support_metadata_only`. A score is not a decision rule; thresholds require independent calibration.
5. **Recompute, never accept.** The validator recomputes every internally derived field from embedded calculation inputs and requires exact agreement with the report (`validation: recompute_complete_report_and_require_exact_match`, `calculation_input_sha256: canonical_json_sha256_over_observer_frame_and_calculation_inputs`).
6. **Explicit input boundaries.** The topology component consumes a bound external adapter attestation (adapter ID, result ID, binary status, and source-result SHA-256) but does not load or validate the external source report; that attestation is an explicit input boundary, not an internally derived topology claim.

### 4.2 Projection Shadow Error and Projection Shadow score

For a preregistered set $S_F$ of uniformly weighted unordered evaluation pairs, with intrinsic distance $d_M$ and frame distance $d_F$:

$$
\alpha_F = \frac{\sum_{C_F} d_M \, d_F}{\sum_{C_F} d_F^{2}} \qquad\text{(disjoint calibration support } C_F\text{)}
$$

$$
\varepsilon_F = \max\!\left(10^{-12}\cdot\operatorname{median}\{d_M > 0 \text{ on } S_F\},\ \operatorname{ulp}\!\left(\operatorname{median}\{d_M > 0 \text{ on } S_F\}\right)\right)
$$

$$
\mathrm{PSE}_{v1}(F) = \frac{1}{|S_F|}\sum_{(i,j)\in S_F} \frac{\left|\, d_M(i,j) - \alpha_F\, d_F\bigl(\pi(i),\pi(j)\bigr)\,\right|}{\,d_M(i,j) + \varepsilon_F\,}
$$

$$
\mathrm{PS}_{v1}(F) = 1 - \operatorname{clip}\bigl(\mathrm{PSE}_{v1}(F),\, 0,\, 1\bigr)
$$

`PSE_v1` is a dimensionless error on $[0, +\infty)$ (lower is better); `PS_v1` is a bounded score on $[0, 1]$ (higher is better). Reports retain raw `PSE_v1` because clipping makes `PS_v1 = 0` unable to rank severe failures. At least one positive intrinsic distance is required. A high `PS_v1` means distance preservation only under the declared observer frame: it does not establish topology, mechanism, behavior alignment, latent truth, intervention validity, or safety.

### 4.3 Structural Observability score

The frozen four-factor definition is

$$
\mathrm{SO}_{v1}(F) = \mathrm{MetricFidelity}_F \times \mathrm{Coverage}_F \times \mathrm{Stability}_F \times \mathrm{TopologyPreservation}_F,
$$

with

$$
\mathrm{MetricFidelity}_F = \max\bigl(0,\ \operatorname{Spearman}(d_M,\ \alpha_F d_F)\bigr)
$$

$$
\mathrm{Coverage}_F = \frac{\operatorname{measure}(\text{observed target support})}{\operatorname{measure}(\text{declared target support})}
$$

$$
\mathrm{Stability}_F = \min_{q \in Q_F} \mathrm{PS}_{v1}(F_q)
$$

$$
\mathrm{TopologyPreservation}_F = \text{binary result of a preregistered external topology adapter attestation.}
$$

$Q_F$ contains the base frame and at least one preregistered admissible perturbation using the same intrinsic/evaluation support and locked scale. The report embeds each frame's observed-distance set and recomputes every `PS_v1(F_q)` rather than accepting caller-supplied stability scores; the base distance set in $Q_F$ must equal the report's observed distances. All four components are required, dimensionless, and bounded on $[0, 1]$. Undefined correlation, unknown coverage, missing perturbation results, or absent topology status makes the score undefined; components are never averaged opportunistically. Every report exposes the components because a failed binary topology adapter saturates the product at zero. Thresholds remain outside the score and require independent calibration.

### 4.4 Local Geodesic Distortion and Local Guidance Discordance

Reserve `LGD` for **Local Geodesic Distortion**. With $S_F(r) = \{(i,j) \in S_F : d_M(x_i, x_j) \le r\}$,

$$
\mathrm{LGD}_{v1}(F; r) = \frac{1}{|S_F(r)|}\sum_{(i,j)\in S_F(r)} \frac{\left|\, d_M(x_i,x_j) - \alpha_F\, d_F\bigl(\pi(x_i),\pi(x_j)\bigr)\,\right|}{\,d_M(x_i,x_j) + \varepsilon_F\,}.
$$

The radius $r$ is expressed in the intrinsic distance unit declared by the frame, and the local support includes zero-distance pairs so that split equivalence classes cannot disappear from the error. `LGD_v1` is a global aggregate over a local subset of the declared evaluation-pair support; it is not a pointwise-anchored score, and an anchored variant would require a separately versioned support contract.

`LGDisc` is a different observable: **Local Guidance Discordance**. For nonzero, oriented guidance vectors $v_k(x)$ ($k = 1, \dots, K$, $K \ge 2$) in one declared coordinate frame,

$$
u_k(x) = \frac{v_k(x)}{\lVert v_k(x)\rVert_2}, \qquad \bar{u}(x) = \frac{1}{K}\sum_{k=1}^{K} u_k(x), \qquad \mathrm{LGDisc}_{v1}(x) = 1 - \lVert \bar{u}(x)\rVert_2^{2}.
$$

The source list, dimensionality, coordinate frame, and orientation rule are preregistered. Zero, missing, nonfinite, dimension-mismatched, or sign-ambiguous vectors fail closed. The score is dimensionless on $[0, 1]$ (lower is better): aligned directions give $0$, two orthogonal directions give $0.5$, and opposing directions give $1$. A high value is directional disagreement under one frame, not proof of a regime boundary or steering risk. `LGD_v1` and `LGDisc_v1` may correlate in practice but are distinct observables and must not share an acronym.

### 4.5 Compatibility with the legacy v0 semantics

Existing `sno.canonical_metrics.v0` artifacts remain readable, but their values are immutable proxy semantics and are never converted or promoted into v1 values (see Endnote E):

| Metric | Legacy v0 compatibility meaning | Formal v1 software status |
|---|---|---|
| `PSE` | Scale-fitted synthetic relative-distance proxy | `PSE_v1`: declared support, scale, epsilon, unit, fail-closed input policy. |
| `PS` | Legacy inverse-error proxy, $1/(1+\mathrm{PSE})$ | `PS_v1 = 1 - clip(PSE_v1, 0, 1)`; the values are not interchangeable. |
| `SO` | Legacy mean-component proxy | Multiplicative `SO_v1` with all four required components. |
| `LGD` | Scale-fitted synthetic local-edge proxy | `LGD_v1` with explicit local radius and shared distance policy. |
| `LGDisc` | Historical bounded-`LGD` proxy | Directional-variance `LGDisc_v1`; the unchanged v0 field is labelled `LGD_bounded_proxy`. |

### 4.6 Supporting geometry primitives

The formal metrics are supplemented by primitives that are each validated as software semantics (E1):

- **Persistent homology** (`persistent_homology.py`): deterministic GF(2) Vietoris–Rips persistence for $\beta_0$/$\beta_1$ with exact bottleneck distance and a known-geometry suite (circle, line, tree, destructive projection).
- **Behavior manifold alignment** (`behavior_manifold.py`): Hellinger and Fisher–Rao distances on behavior distributions, deterministic behavior distance matrices, Isomap geodesics with fail-closed disconnected-graph handling, and `rho_geo`, an activation–behavior alignment statistic.
- **Analytical B-spline KAN/MFKAN core** (`bspline_mfkan.py`, shared with Orion and DKM — the historical-cartography and real-time-mesh layers named in the observer-frame stack table): vectorized Cox–de Boor evaluation, true $Z_1 \to Z_2$ multifidelity structure, basis-credit diagnostics, firing-rate cap, activation-band ablation, a Bernoulli objective with additive residual logit $\Phi_\delta$, and nested Platt/isotonic calibration. All of it is diagnostic under the NG-2 gate (§7.6).
- **Support-credit diagnostics** (SOA v1): per-node support counts, dense-node share, credit concentration, telemetry-blind separation, and control-field summaries for observer-frame comparison.
- **Cross-stack pin ledger** (`stack_pin_ledger.py`): a digest-pinned record of the validated commit of each repository, with deterministic drift detection.

### 4.7 Off-Manifold Energy: research proposal only

OME is the path cost of an intervention trajectory relative to a fitted behavior manifold. It appears throughout the v1.3 corpus as the fourth metric. It has **no formal-v1 contract and no implementation**.[^40] Any sentence in the corpus that treats OME as a measured or established quantity is void under the writing rules; the accurate current phrasing is *intervention-quality measurement as an unexecuted research direction*.

### 4.8 Software validation surface

The frozen protocol and its deterministic reference fixture are validated with:

```sh
uv run ng-validate-formal-sno-metrics \
  --protocol protocols/metric_contracts/sno_formal_metrics_v1.json \
  --report tests/fixtures/formal_metrics/valid_reference_v1.json
```

Observed output on 2026-12-25 (exit code 0):

```json
{
  "claim_classification": "formal_metric_validation_not_sno_validity",
  "errors": [],
  "evidence_class": "FORMAL_METRIC_IMPLEMENTATION_VALIDATION",
  "metric_ids": ["LGD_v1", "LGDisc_v1", "PSE_v1", "PS_v1", "SO_v1"],
  "protocol_valid": true,
  "schema_version": "sno.formal_metrics_validation.v1",
  "scientific_claim_ready": false,
  "valid": true
}
```

The formal metric test file also passes: `uv run pytest tests/test_formal_metrics.py -q` → `35 passed`. Implementation and reference tests establish software semantics only; scientific measurement validity, uncertainty calibration, held-out thresholds, model-facing validity, topology recovery, behavior alignment, intervention validity, and safety remain open.[^41]


---

## 5. Evidence Discipline as Experimental Methodology

The program's central engineering claim is that claim discipline must be executable, not aspirational. This section describes the mechanisms as a methodology: each mechanism is an invariant with an enforcement surface and an observable consequence.

### 5.1 Evidence stages and claim discipline

Every artifact declares an evidence stage from Definition 4 (E0–E5), and no result may inherit a higher stage across repositories, splits, or artifacts.[^42] Protocols declare an `evidence_stage` and an `evidence_stage_ceiling` (for example, the G5 v0.4 preregistration declares `evidence_stage: E1` and `evidence_stage_ceiling: E2`), and reports carry a `claim_classification` string that names what the artifact is not (for example, `formal_metric_implementation_not_sno_validity`, `synthetic_geometry_diagnostics_not_model_evidence`, or `execution_readiness_and_preregistration_only_not_localization_evidence`).

### 5.2 Frozen JSON contracts

Every measurement line is a digest-pinned protocol file: splits, seeds, rosters, thresholds, cost policies, exclusions, and unsupported-claim inventories are fixed before any metric value is read. Examples include `protocols/metric_contracts/sno_formal_metrics_v1.json`, the Stage 2 known-geometry protocol, generator spec, analysis spec, calibration lock, and preregistration contracts, the Systems Resonance G5 preregistration and execution protocols (v0.4, v0.5, v0.6), the Inkling-2-Mini experiment-set contract `neural_geometry_inkling2_mini_experiment_set_v1.json` and its v2 execution protocol, and the `tomographic_mfkan_ng2d_decision_v0.json` decision contract.[^43] A contract that does not name its split roles, exclusions, and non-claims is not a contract.

### 5.3 Split and seed firewalls

Training, calibration, primary, and replication support are disjoint at the group or cluster level, and prompt-level resampling is prohibited for confirmatory claims. Consumed splits are never refit or rerun under the same contract. In G4 v0.4 the 30 unique-sequence prompt sets were partitioned into 14 training, 6 calibration, 6 primary, and 4 sealed replication groups with zero duplicate prompt sequences and zero overlapping prompt texts across splits (§6.2).[^44] In Stage 2G, each successor contract reserved fresh disjoint seeds; the v1 primary and replication remain unread after the v1 calibration failure. The Inkling-2-Mini four-observable G4/G5 experiment reuses the 26 opened G4 v0.4 groups as a separate exact-roster instance; the four `letters`-family replication groups remain sealed and unopened.

### 5.4 One-shot authorization and fail-closed abstention

Any execution that touches a model, a held-out split, or a lab payload requires a separate explicit owner authorization consumed once. Contracts carry `execution_authorized = false` until that moment, and validators reject self-arming.[^45] Examples of the guarded surfaces include `--authorize-one-shot-primary-evaluation`, `--authorize-v2-calibration-execution`, `--authorize-stage2g-v3-development-execution`, `--authorize-inkling2-experiment-one-shot-v1`, and `--authorize-inkling2-experiment-one-shot-v2`. The G5 v0.4 preregistration's authorization block holds every flag false: `execution_authorized`, `model_load_authorized`, `record_generation_authorized`, `localization_measurement_authorized`, `shortcut_refit_authorized`, `replication_authorized`, `atlas_admission_authorized`, `resonance_episode_evaluation_authorized`, `product_promotion_authorized`, and `explicit_one_shot_authorization_present`; the Inkling v2 protocol holds `execution_authorized`, `model_cache_access_authorized`, `model_load_authorized`, `one_shot_authorization_present`, `record_generation_authorized`, and `scientific_claim_authorized` false. Each one-shot run used a separately armed outside-Git protocol and consumed it once. Missing, tampered, or out-of-contract evidence yields refusal, not inference.

### 5.5 Negative-result preservation

Failed gates are retained as first-class artifacts with their fixtures and thresholds intact, and retuning after inspection is prohibited. The Stage 2E v1 primary failure, the Stage 2G calibration failure, the Stage 2G v2 and v3 development failures, the G6 nullification, the G4 v0.3 invalidation, the G5 v0.4/v0.5 failures, and the Inkling v1 coupled-null analysis defect are all in §8 with their exact numbers.[^46] The Inkling v1 package is preserved unmodified and superseded by v2. A failed gate is not deleted, re-run, and re-reported; it is the record.

### 5.6 Cross-stack pin ledger

The stack pin ledger (`protocols/governance/stack_pin_ledger_v1.json`, checked by `stack_pin_ledger.py`) records, per repository, the validated `main_commit`, validation commands, and drift policy (`fail_on_pin_mismatch: true`, `fail_on_dirty_worktree: true`, `allow_missing_sibling_repositories: true`, `pin_refresh_trigger: "refresh before any release, adapter pin update, or M2 audit"`). It covers `neural-geometry`, `systems-resonance`, `structural-observability-algorithms`, `observer-frame-system`, `ofs-runtime`, `distributed-knowledge-mesh`, `orion-cartography-suite`, `neural-stratum`, `invariantcomputer`, and `reliability-instrumentation`. The ledger test passes: `uv run pytest tests/test_stack_pin_ledger.py -q` → `5 passed`.[^47]

### 5.7 Read-only integration and non-inheritance

Integration surfaces are built so that data can flow while evidence cannot be promoted:[^48]

- **Observer Frame System (OFS) Core** hosts additive, removable, reference-only adapters (`REFERENCE_ONLY`, `UPSTREAM_EVIDENCE_NOT_INHERITED`, `NO_AUTHORITY`) for SO legacy and SOA v1 records, KAN-JSON v1.1/Multi-Fidelity KAN (MFKAN) receipts, Neural Stratum L3, Structural Spectrography v0.1, Neural Geometry, and Systems Resonance G4 v0.4 receipts with claim-rung ceilings.
- **Neural Stratum** exports sealed SOA v1 Mutual Observability Field (MOF)/Shadow and Spectrography bundles with an OFS L3 reference-only manifest.
- **InvariantComputer** imports the read-only `neural-atlas-bundle.v1` with SHA-256 verification, raw-payload marker rejection, E0–E2 claim rungs only (E3 rejected), `authorityState == NO_AUTHORITY`, `VIEW_ONLY`, and `Act: DISABLED`.

### 5.8 Outside-Git payload quarantine

Raw prompts, hidden states, activations, logits, distance matrices, bootstrap arrays, W&B offline runs, and `.gguf`/`.safetensors` weights stay under `NG_LAB_ROOT` (`$NG_LAB_ROOT`) or `/tmp`. Only validated metadata-only manifests enter Git. The G4 v0.4 receipt records `prompt_text_persisted_in_receipt: false` and `raw_activations_persisted_in_receipt: false`, with its raw payload location outside Git. The Inkling plan records `prompt_text_persisted: false`, `hidden_states_persisted: false`, `logits_persisted: false`, and `raw_payloads_persisted: false`, and its six-file package contains aggregate metric vectors and results only.

### 5.9 Validation and reproducibility surface

The software state reported in this paper was validated on December 26, 2026 with these exact commands (results in §6.7 and §7.8): `uv run pytest -q` in `neural-geometry` (1650 passed, 15 skipped), `uv run python scripts/validate_stage.py no-model` (exit 0), `uv run pytest -q` in `systems-resonance` (244 passed, 1 skipped, 8 subtests passed), `make check` in `neural-stratum` (1106 passed, PASS), `go test ./...` in `invariantcomputer/runtime` (19 packages: 15 ok, 4 no test files) plus `make session-integration`, and `uv run pytest -q` in `reliability-instrumentation` (242 passed).

**Software-state update, December 28, 2026.** In `neural-geometry`, `uv run pytest -q` reports `1855 passed in 283.13s`; `uv run python scripts/validate_stage.py no-model` exits `0`; `uv run ng-validate-project-governance --repo-root .` reports `valid: true` with `310` registered package entry points and `0` undocumented commands; and `uv run ng-run-inkling2-module-tap-capture-v3 --validate-protocol` returns `valid: true` with `execution_authorized: false` and `authorization_consumed: false`. In `invariantcomputer`, `make proto-lint`, `make check-generated`, and `make proto-breaking` exit `0`, `cd runtime && go test ./...` passes all packages, and `make swift-test` exits `0` (ICWorkspace 52 tests). In `worldset-os`, `node verification/verify_neural_atlas_mode.mjs` reports `NEURAL ATLAS OK` with the M4 manifest `c5d0f5ce…7a01` matching.


---

## 6. Experimental Systems and Protocols

### 6.1 Synthetic known-geometry line (Stages 2A–2G)

**Design.** The Stage 2 known-geometry line is a deterministic synthetic line/cycle family with matched preserving, destructive, no-geometry, and out-of-library controls. The four split roles (development/calibration/primary/replication) and four disjoint seed namespaces are frozen in the Stage 2A preregistration protocol, which binds the metric definitions to formal v1 and requires latent-instance resampling with matched controls traveling together. The Stage 2B generator materializes cases in memory and persists only digests and validation metadata outside Git; validation proves byte-identical regeneration for equal inputs, semantic variation across latent seeds, matched latent/nuisance digests, exact coverage, and disjoint seed namespaces. The Stage 2C analysis specification selects `PS_v1` as the primary endpoint and `PSE_v1` as its audit companion, retains one global condition-invariant threshold, restricts fitting to calibration, requires perfect preserving, destructive, no-geometry, and abstention control behavior before a lock is created, and fixes a 95% family-stratified percentile cluster bootstrap with 10,000 resamples over latent fixture instance seeds. The Stage 2D calibration lock consumed calibration instances and selected `PS_v1` scale `0.993041401022` and global threshold `0.956320231636`; exactly one of seven candidates passed every frozen control constraint.[^49]

**Stage 2E primary (v1, consumed once).** The one-shot primary run produced a valid `FAIL_CONTROLS` package: 11 of 12 decisions matched, but `line_identity` latent index `0` scored `PS_v1 = 0.948257770161`, below the frozen `0.956320231636` threshold, and was incorrectly rejected. Preserving recall was `0.75`, reject recall `1.0`, balanced accuracy `0.875`, and out-of-library abstention `1.0`. No scale, threshold, observer, metric, or decision rule was changed and replication was not read.

**Stage 2F redesign (v2).** Stage 2F0 froze a contract-only redesign boundary; Stage 2F1 fixed the 16 development clusters into fit and check halves, isolating scale-fit and threshold-fit subroles, and froze the 12-cell workload at 1,152 cases and 106,368 planned pair observations. Stage 2F2's fail-closed runner ran the full development workload once and passed all 12 check cells with a minimum two-sided margin of `0.108910005248`. Stage 2F4 consumed calibration once and passed, freezing global scale `0.999439816703` and threshold `0.782257923852`. Stage 2F5 consumed primary once and passed all 1,152 cases with minimum margin `0.083186905060`. Stage 2F6 consumed the independent replication split once and passed all 1,152 cases with minimum margin `0.087597704689`; its four separately reported 10,000-resample intervals were `[1.0, 1.0]` for preserve recall, reject recall, balanced accuracy, and out-of-library abstention. The review decision is `PASS_REPLICATION_GATE`. None of these splits may be rerun or refit under the same preregistration.

**Stage 2G (model-entry bridge).** Stage 2G preregistered line/cycle/tree coverage, fresh split and seed reservations, observer-frame and topology contracts, and a 4,224-case development workload across 12 nuisance cells. The metric-training split was consumed once and passed (`stage2g_metric_training_lock_9d9e7e159ca1da6eb140`). The calibration split was consumed once and failed (`stage2g_calibration_lock_d45935d44f425f630bd8`); the failure review found three design problems: the calibration `PS_v1` values are not strictly separable by the frozen one-global-threshold rule; the distance-only topology target is not reliably identifiable by the frozen one-global-absolute-threshold adapter; and the passing abstention result measures deterministic known-family routing rather than observer-derived out-of-library detection. The v2 redesign's development role was consumed once and ended as `FAIL_OPERATIONAL` (`known_geometry_stage2g_v2_development_execution_v1_d3dcb2ca29051b61d52e`) because `distance_q50` and `triangle_slack_q10` had zero median absolute deviation for every candidate (and candidate `0.0` also had zero MAD for `graph_edge_density` and `graph_max_degree_fraction`), while the frozen analysis contract requires positive MAD. The v3 successor's development role was consumed once and ended as `FAIL_DEVELOPMENT_CHECK` (`known_geometry_stage2g_v3_development_execution_v1_c86e1749d7a24ff13523`): all 4,224 cases executed, the nine-feature positive-MAD OOD reference fit completed, and candidate tolerance `0.02` was selected; but the frozen LGD ordering gate produced a check margin of `-0.084105444818` after a positive selection margin of `0.171150708544` (a high-noise control inversion), and the OOD check was `0.051587301587` against a `0.05` limit — 104 recognition errors among 2,016 cases, four more than the maximum integer count of 100, with a one-sided binomial upper-tail probability of approximately `0.385896629915` at $p = 0.05$, so the review classifies the OOD miss as a secondary finite-sample overrun rather than a confirmed structural OOD defect. The v3 review does not authorize a retry, a v4 contract, or any model-facing claim.[^50]

### 6.2 System Resonance G4 v0.4 exact-roster confirmatory protocol

**Model and snapshot attestation.** `EleutherAI/pythia-410m-deduped`, revision `c4fc8d586d62df497f1f9b69d66d3ca419992d3e`, 8 attested files, `1,824,952,788` bytes, CPU `float32`, `local_files_only=True`.[^51]

**Roster construction.** Starting from the 36 prompt sets in the `neural-geometry` remediation commit `v0.1.0-mitnc`, six sets were excluded: `weekdays_v0` and `weekdays_shuffled_labels_v0` (permanently consumed in G3R); `weekdays_line_order_control_v0` (shares 7/7 prompt texts and sequence with the G3R-consumed `weekdays_v0`); `compass_octants_fullword_v0` and `compass_octants_fullword_shuffled_labels_v0` (exact duplicate sequences of `compass_octants*`); and `months_line_order_control_v0` (exact duplicate sequence of `months_v0`). The remaining 30 unique-sequence sets were partitioned into 13 prompt-text-disjoint connected components and assigned atomically by deterministic SHA-256 hashing with `split_salt = "systems-resonance-pythia410m-g4-v0.4"` before model load: 14 `shortcut_training` groups (6 components: 6 structured, 8 control), 6 `shortcut_calibration` groups (3 components: 3 structured, 3 control), 6 `primary_evaluation` groups (3 components: 3 structured, 3 control, 50.0% structured), and 4 sealed `replication` groups (1 `letters`-family component). `split_summary` records `0` duplicate prompt sequences and `0` cross-split shared prompt texts; the assignment digest is `671f13f51628bcd905cd36002885a84ec092767b40e7573c967e8b24ff074157`.[^52]

**Target and map family.** The target vector at layer 24 consists of four formal-v1 observables: `PSE_v1`, `Spearman_fidelity`, `LGD_v1`, and `neighbor_edge_recall`. The predictor is the layer-12 formal-v1 vector. The model class is a 4-to-4 affine ridge map with `selected_penalty = 1.0` (selected on calibration only), an unpenalized intercept, and train-only median/IQR normalizers.

**Controls.** Three frozen controls: `layer_persistence` (layer 12 as the prediction of layer 24), `training_mean`, and a non-degenerate `flat_feature_ablation` (selected penalty `100.0`).

**Permutation nulls.** Two multi-draw nulls with $B = 1000$ and seed `73021`: a row-level target-permutation null, and a coupled family-block permutation null that permutes whole prompt families together so that within-family correlation cannot inflate significance.[^53]

**Cost accounting.** Exact FLOP accounting includes the explicit $O(n^2 d)$ distance cost and ridge evaluation; `extrapolated_from_primary_subset` is `false`. Mean baseline cost is `3.232e11` FLOPs per query and mean shortcut cost is `1.851e11` FLOPs per query, with a break-even at `46.65` queries and a recurring-60 log shortcut gain of `+0.099851`.

**Gates and receipt.** The run passed all 13 fail-closed gates in `system_resonance.neural_g4_v04`, including full-rank non-degenerate matrices, direct-replay fidelity, cross-split prompt-text firewall, the three control gates, both null gates, the cost gate, and `replication_remained_unopened` (see Endnote C). The receipt is `artifacts/reference/neural-geometry-pythia410m-g4-primary.v0.4/receipt.json` with `receipt_sha256 = 743f26654ea07d3ab594fa433e31757eb39eced4786e5ff5f795fca189d40b4b`; `group_records.jsonl` has SHA-256 `63befd1b213bcdb0a3fd208692bdab62935bd32245c79a9bc9e748462877636a`; the run executed at `2026-12-24T15:36:07.143544Z` and rules G5 `ELIGIBLE_FOR_SEPARATE_G5_REAUTHORIZATION`.[^54]

### 6.3 G5 fixed-map localization protocol (v0.4, v0.5, v0.6)

The G5 design asks where the exact finite-roster predictive and amortized FLOP advantage of the frozen G4 v0.4 map persists without refitting, reselecting, or renormalizing. The design evaluates 9 cells across the 26 leak-free opened v0.4 groups (234 observations): 8 final-token neighbor cells (4→16, 6→18, 8→20, 10→22, 8→24, 10→24, 14→24, 16→24) plus one non-expanding penultimate-token observer-ablation cell (layer 12 penultimate → layer 24 final); the 4 `letters`-family replication groups stay sealed. Every cell reports `overall_primary_macro_nrmse`, `structured_primary_subgroup_macro_nrmse`, `control_primary_subgroup_macro_nrmse`, `per_group_within_0_50_count`, and `raw_per_metric_rmse`, and the structured subgroup must beat all four frozen controls. A cell is a pocket candidate only when the predictive gate passes (candidate macro error ≤ `0.50`, at least `4/6` groups within `0.50`, candidate beats all controls, direct replay error ≤ `1e-4`) and the cost gate passes (`shortcut_gain > 0`). [^55]

Three protocol versions were consumed, each once, and none may be retried:

- **v0.4** (design `85ccae42…`, consumer binding `d9563ad5…`, armed protocol `abbcf785…`): the one-shot `pythia410m-g5-localization-20261224-v0.4` was consumed on 2026-12-25 and failed after authorization consumption with `ValueError: G5 scientific prompt or pair counts drifted`. The producer had checked `pair_count` against source prompts instead of structure distance units; the repair is `neural-geometry` `v0.1.0-mitnc`. [^56][^57]
- **v0.5** (design `83f8e24f…`, consumer binding `28709650…`): the one-shot `pythia410m-g5-localization-20261225-v0.5` (package `g5-scientific-cd9be85b-b3e1-47f0-955f-ab5dc7cbeb9a`) completed on the M5 Pro with exit status `2` and zero eligible candidate cells. Payload-free diagnosis found that G5 record generation used the legacy G3R v0 proxy adapter (`[PS, SO, LGD, PSE]`, `LGD == PSE` in all 234 records, median normalized component-3 z-score up to `+3.67`) instead of the formal-v1 G4 vector `[PSE_v1, Spearman_fidelity, LGD_v1, neighbor_edge_recall]` on which the frozen map and normalizer were fit.
- **v0.6** (design `b9bbd4cb…`, consumer binding `53f66fc2…`, armed protocol `a9139e12…`): `neural-geometry` PR #34 (`v0.1.0-mitnc`) wired `formal_v1_metric_vector_at_token` and a fail-closed record metric-metadata guard; `systems-resonance` PR #12 (`v0.1.0-mitnc`) added the v0.6 design and consumer binding. The owner-authorized one-shot ran once on the M5 Pro (`2026-12-26T05:08:35.448833Z` to `2026-12-26T05:17:15.382446Z`; `pythia410m-g5-localization-20261225-v0.6`, package `g5-scientific-794b42f1-74ec-4ad8-8a91-abc6fe765f03`); the result is in §7.4.

The independent consumer structural package replay was later aligned with the producer manifest (role-keyed `artifacts` entries with `path`, `sha256`, and `size_bytes`) in `systems-resonance` PR #14 (`v0.1.0-mitnc`).

### 6.4 NG-2 tomographic surrogate comparison and NG-2d decision

The NG-2 evaluation used a 120-row Pythia `Z1 → Z2` tomographic dataset from five offline cached Pythia scales (`pythia70m`, `pythia160m`, `pythia410m`, `pythia1b`, `pythia1_4b`) and 12 scan panels (6 positive/probe panels and 6 shuffled-label negative controls across 4 panel families): 60 `Z1_COARSE_MORPHOLOGY` rows (21 exploratory passes, 39 fails) and 60 `Z2_REGIONAL_TOMOLOGY` rows (37 passes, 23 fails). Simple baselines were `majority_pass_rate = 0.5167`, `panel_family_rate = 0.6167`, and the leakage-sensitive `role_rate = 0.8500`. The analytical B-spline MFKAN reached `0.7333` primary accuracy, `0.2137` Brier, `0.9250` leave-one-model-out (LOMO), `0.8688` leave-one-family-out (LOFO), and `0.8500` leave-one-panel-out (LOPO). The explicit BCE-trained `TomographicMLPBaseline` reached `0.9833` primary accuracy, `0.0227` Brier, `0.9750` LOMO, and `0.8875` LOFO. The gate `tomographic_mfkan_escalation_gate_v0` therefore failed closed (`grouped_model_beats_mlp_baseline: false`, `grouped_family_beats_mlp_baseline: false`) with verdict `hold_mfkan_as_diagnostic_runner`.[^58]

A sparsity/diagnostic follow-up evaluated seven frozen MFKAN variants (`hidden_units = 16`, `epochs = 80`) including a Bernoulli log-likelihood objective, nested Platt and isotonic calibration, a straight-through firing-rate cap (`0.5`, weight `5.0`), and L1 regularization (`0.01`). The Bernoulli objective improved LOMO accuracy from `0.925000` to `0.950000` (Brier `0.081436 → 0.042201`), and the Bernoulli plus firing-cap variants reached `0.958333` LOMO with Brier `0.0334–0.0341`, while maximum hidden firing rate fell from `1.0` to `0.5625`. Nested calibration was worse (LOMO `0.825000`; LOFO `0.837500`/`0.762500`), and all seven variants still failed the gate (best primary accuracy `0.750000` versus `role_rate 0.850000`; both grouped-baseline comparisons false).[^59]

Under the preregistered NG-2d pass-or-retire decision contract (`protocols/measurement_contracts/tomographic_mfkan_ng2d_decision_v0.json`), the bound evidence rendered the disposition `retired_from_tomographic_observer_line_pending_z3`: all seven frozen variants hold the gate and the explicit BCE MLP baseline remains ahead on every grouped split. The disposition receipt (outside Git) has SHA-256 `ddebf7d10d5963e99d9332461a3e8189f67f27841c4db09edb982bfc323e77ae`. The diagnostic-runner role and the DKM/Orion continuous-regression role are unchanged; reopening requires a separate Z3-scale preregistration with authorized grouped support. The validator `uv run ng-validate-tomographic-mfkan-ng2d-decision --repo-root .` returns `valid: true`, `execution_authorized: false`, `frozen_variant_count: 7`.[^60]

### 6.5 Structural Observability Algorithms v1

SOA v1 (`structural-observability-algorithms` `v0.1.0-mitnc`) publishes the record stack (`FrameRecord`, `MOFRecord`, `RankingRecord`, `CalibrationRecord`, `ShadowRecord`), observation-aware affinity blending, shadow-aware diffusion, paired observer-frame comparison (`compare_observer_frames_v1`), and support-credit reporting (`build_observer_support_credit_report`) plus control summaries. Its formal specification is `docs/formal/structural_observability.tex` (v0.2-latex, 2026-06-10). The synthetic partial-observability suite compares baseline Neumann diffusion with shadow-aware diffusion and observation-aware blending on identical synthetic meshes across `full_observability`, `root_censored`, `root_plus_25pct_censored`, `nonroot_parent_censored_control`, and `degraded_both_channels` regimes. In the 4-way Orion/DKM parity readout (DKM `tier2-private-ref`, Orion `tier2-private-ref`), the full-observability root MRR was `0.8750` for SOA v1 (B-spline, MFKAN, or MFKAN with shadow gate) versus `0.2307` for the legacy `ps_suite` + MLP baseline; under partial observation (root-censored plus 25% dropout) it was `0.6264` versus `0.1080`. Preserved limits remain: 2D grid localization error `9.65–12.91` cells, `lead_time_mean` `-12.42` to `-13.92` steps, and slower pure-NumPy B-spline fit time at this grid size.[^61]

### 6.6 Cross-stack integration surfaces

- **Observer Frame System Core** (`observer-frame-system` `proprietary-ref`): additive, removable, reference-only adapters for SO legacy and SOA v1, KAN-JSON v1.1/MFKAN receipts, Neural Stratum L3, Structural Spectrography v0.1, Neural Geometry, and Systems Resonance G4 v0.4 receipts with claim-rung ceilings. `make check` → `820 passed`; adapter-removal validation → `767 passed / PASS`. The tracked OFS root version is `0.1.0.dev12`; `ofs-runtime` actively selects `0.1.0.dev15`; a `0.2.0a1` candidate was built outside Git and not runtime-adopted. A later commit (`observer-frame-system` `proprietary-ref`) adds `NeuralFolioCartographyReceiptV1` and `NeuronHeadCaptureReceiptV1` to the Neural Geometry claim-rung ceilings at E1; `uv run pytest tests/test_scientific_adapters_v1.py -q` → `48 passed`.[^62]
- **OFS scientific-bundle attestation** (`ofs-runtime` `proprietary-ref`): the read-only Python attestor supports the `OFS_BUNDLE_DIGEST_V1`, `OFS_BUNDLE_DIGEST_V1_M2`, `OFS_BUNDLE_DIGEST_V1_M3_FOLIO`, and `OFS_BUNDLE_DIGEST_V1_M4_NEURON_HEAD` digest profiles, validates the `folioSpine` and `neuronHeadCapture` sections fail-closed, and allows `NeuralFolioCartographyReceiptV1` and `NeuronHeadCaptureReceiptV1` at E1; `cd ofs-runtime/runtime && uv run pytest tests/test_scientific_bundle_attestation.py -q` → `64 passed, 1 failed` (pre-existing `test_adapter_package_requirement_and_core_identity_are_not_poisoned`).[^84]
- **Neural Stratum bridge** (`neural-stratum` `tier2-private-ref`, then `tier2-private-ref`): `build_stratum_soa_ofs_bundle` exports sealed SOA v1 MOF/Shadow and Spectrography bundles with an OFS L3 reference-only manifest. The deterministic chain exporter (`src/neural_stratum_dev/neural_atlas_bundle_export.py`) builds a metadata-only `neural-atlas-bundle.v1` fixture over a fixed six-node synthetic world (telemetry-blind `n2` via staleness and `n4` via non-admission), binding the real bridge content digests, the G4 v0.4 receipt (`9c891826…`), the G5 v0.4 preregistration (`85ccae42…`), the NG-2 hold, and the OFS KAN-JSON v1.1 surrogate-receipt schema digest with explicitly placeholder metrics. Full suite: `1106 passed`; `make check` PASS.[^63]
- **InvariantComputer** (`invariantcomputer` `tier2-private-ref`, chain fixture `tier2-private-ref` on `origin/main`): SHA-256-verified read-only import of `neural-atlas-bundle.v1` in Go (with a Swift supervisor integration expectation). The importer rejects raw-payload markers, admits only E0–E2 claim rungs (E3 rejected), and sets `authorityState == NO_AUTHORITY`, `VIEW_ONLY`, `Act: DISABLED`. `runtime/internal/scientificbundle/import_chain_test.go` exercises 14 tamper rejections against the chain-produced fixture; `go test ./...` passes 19 packages (15 with tests, 4 with no test files) and `make session-integration` passes the Swift supervisor test `runtimeSupervisorRestartsOnce` ("The supervisor opens a real workspace session and restores one killed runtime").[^64]
- **Reliability Instrumentation** (`reliability-instrumentation` `tier2-private-ref`): the SOA v1 MOF adapter (`mof_adapter_v1.py`, `UPSTREAM_V1_COMMIT = "v0.1.0-mitnc"`, `SHADOW_V1_SCHEMA_VERSION = "shadow-record.v1.0"`, `SHADOW_V1_METHOD = "paired_mof_comparison_v1.0"`) preserves the v0.8 frozen digests. The structural ablation report propagates the v1 shadow vocabulary into each topology result's `visibility` block: `telemetry_blind_nodes`, `shadow_gap_detected`, `telemetry_observability` (per-root 0/1 support map), and `telemetry_observability_method = "structural_ablation_root_visibility_v1_mapping"`. The v0.6 report schema was extended additively, and the frozen report digest is now `80a026fe1900722f1c105047e469950867851ab44d93ce3d29945e8bf8c0da55`. Suite: `242 passed`; `ruff check src tests`: `All checks passed!`.[^65]

### 6.7 Software validation results

All validations below were run on December 25–26, 2026 against the commits named in §6.6 or, for the Inkling-2-Mini and G5 v0.6 successor rows, against `neural-geometry` `v0.1.0-mitnc` (`origin/main` after PR #40) and `systems-resonance` `v0.1.0-mitnc` (`origin/main` after PR #14):

| Repository | Command | Result |
|---|---|---|
| `neural-geometry` | `uv run pytest -q` | `1650 passed, 15 skipped` |
| `neural-geometry` | `uv run python scripts/validate_stage.py no-model` | exit 0 (docs link/secret/placeholder scans clean) |
| `neural-geometry` | `uv run ng-validate-formal-sno-metrics --protocol protocols/metric_contracts/sno_formal_metrics_v1.json --report tests/fixtures/formal_metrics/valid_reference_v1.json` | `valid: true`, `protocol_valid: true`, `scientific_claim_ready: false` |
| `neural-geometry` | `uv run pytest tests/test_formal_metrics.py -q` | `35 passed` |
| `neural-geometry` | `uv run ng-geometry-diagnostics-report --output /tmp/ng-geometry-diagnostics/report.json` then `uv run ng-validate-geometry-diagnostics-report --report /tmp/ng-geometry-diagnostics/report.json` | valid true, gate_count 7, passed true |
| `neural-geometry` | `uv run pytest tests/test_geometry_diagnostics_report.py tests/test_tomographic_mfkan_ng2d_decision.py -q` | `11 passed` |
| `neural-geometry` | `uv run ng-validate-tomographic-mfkan-ng2d-decision --repo-root .` | `valid: true`, `execution_authorized: false`, `frozen_variant_count: 7` |
| `systems-resonance` | `uv run --locked --group dev pytest -q` | `244 passed, 1 skipped, 8 subtests passed` |
| `systems-resonance` | `uv run system-resonance-validate-neural-g5-v06 --repo-root .` | `valid: true`, status `valid_but_blocked_pending_one_shot_authorization`, `execution_authorized: false` |
| `systems-resonance` | `uv run system-resonance-validate-neural-g5-v06-execution --repo-root .` | `valid: true`, status `valid_but_blocked_pending_owner_one_shot_authorization`, `execution_authorized: false` |
| `neural-geometry` | `uv run pytest tests/test_inkling2_observer.py tests/test_inkling2_experiment_contract.py tests/test_inkling2_experiment_runner.py tests/test_inkling2_experiment_analysis.py tests/test_inkling2_result_review.py tests/test_inkling2_v2_result_review.py -q` | `21 passed` |
| `neural-geometry` | `uv run python -m neural_geometry.inkling2_experiment_contract --contract protocols/measurement_contracts/neural_geometry_inkling2_mini_experiment_set_v1.json` | `valid: true`, `execution_authorized: false`, `measurement_cell_count: 9`, `visit_count: 48` |
| M5 Pro G5 v0.6 package replay | `uv run ng-validate-system-resonance-g5-localization-package --consumer-repo-root ../systems-resonance --protocol .../neural-geometry-pythia410m-g5-fixed-map-localization-execution.v0.6.json --design-protocol .../neural-geometry-pythia410m-g5-fixed-map-localization-preregistration.v0.6.json --package-dir .../package` | `valid: true`, `candidate_final_token_cell_count: 7`, `scientific_candidate_found: true` |
| M1 Max Inkling v2 package replay | `python -m neural_geometry.inkling2_experiment_runner --repo-root . --protocol .../neural_geometry_inkling2_mini_execution_protocol_v2.json --validate-package .../package` | `valid: true`, `candidate_final_token_cell_count: 9`, `g4_primary_macro_error: 0.39248446609602466` |
| `neural-stratum` | `make check` | `1106 passed`; PASS lines include `NO_AUTHORITY` |
| `invariantcomputer/runtime` | `go test ./...` | 19 packages: 15 `ok`, 4 no test files |
| `invariantcomputer` | `make session-integration` | `Test "The supervisor opens a real workspace session and restores one killed runtime" passed` |
| `reliability-instrumentation` | `uv run pytest -q` | `242 passed` |
| `reliability-instrumentation` | `uv run ruff check src tests` | `All checks passed!` |



### 6.8 Inkling-2-Mini cross-architecture experiment set (2026-12-26)

**Model and runtime.** `Inkling-2-Mini-oQ4e-mtp` is an oQ4e mixed-precision MLX quantization (oMLX v0.8.1) of `thinkingmachines/Inkling-2-Mini`, a looped multimodal mixture-of-experts with 26.389B total and 3.4B active parameters. The checkpoint is outside Git on the M1 Max at `$OMLX_MODELS_DIR/Inkling-2-Mini-oQ4e-mtp`: 15 files, `16,873,811,514` bytes, with every SHA-256 digest frozen in the contract. Architecture constants: `Inkling2LoopForConditionalGeneration`, `hidden_size = 2304`, `24` layers, loop core `6..18` repeated `3` times = `48` layer visits plus the final-norm readout at index `48`, `vocab_size = 201024`. Runtime: local Apple M1 Max host, Apple M1 Max, 32 GiB, macOS 26.2, Python 3.11.18, oMLX 0.8.9, MLX 0.32.5, mlx-lm 0.32.3.dev8, mlx-vlm 0.8.1, transformers 5.25.1, numpy 2.3.5.

**Observer frame.** The oMLX Inkling2 implementation exposes `Model.forward(inputs, cache=None, input_embeddings=None, return_hidden=True, capture_layer_ids=<visits>)`. Captured states at visits `0..47` are the partial block sums entering each layer visit; index `48` is the final-norm readout. The frame is text-only (no image tokens), batch size 1 with no padding (the forward accepts no attention mask and leaves `KVCache.left_padding` unset when `cache=None`), and the final non-padding token. Visits `6`, `18`, and `30` capture the identical prelude state, so the cell grid avoids `18` and `30` as source visits.

**Pre-run probe.** A metadata-only probe on 2026-12-26 loaded the checkpoint through `omlx.patches.inkling2.vlm.load`, captured visits 24 and 48 for all 26 opened groups (741 prompts, `113.2 s` forward time, about `15.5 GB` active MLX memory), and produced finite Inkling four-observable vectors for every group with zero `LGD_v1 == PSE_v1` rows; it is harness evidence only and is not a G4/G5 result.

**Metric basis and cells.** The Inkling four-observable vector `[PSE_v1, Spearman_fidelity, LGD_v1, neighbor_edge_recall]` (named `metric_basis_name = "inkling_four_observable_vector_v1"` in the v4 capture protocol, with `formal_metric_contract_components = [PSE_v1, LGD_v1]`, `experiment_specific_components = [Spearman_fidelity, neighbor_edge_recall]`, and `formal_metric_contract_metrics_not_computed = [PS_v1, SO_v1, LGDisc_v1]`) is computed with `build_full_rank_formal_v1_target_vector`, least-squares `scale_fit = dot(expected, observed) / dot(observed, observed)` per prompt set and state, `local_radius = 1.0`, expected graph distances over distance units, and the neighbor mask at graph distance 1. The doubled nine-cell visit grid mirrors Pythia G5: fixed gap 24 (`8→32`, `12→36`, `16→40`, `20→44`), fixed target 48 (`16→48`, `20→48`, `28→48`, `32→48`), and observer ablation (`24` penultimate → `48` final). The same 26 opened G4 v0.4 groups and four sealed `letters` replication groups are used.

**Protocols.** The payload-free contract is `protocols/measurement_contracts/neural_geometry_inkling2_mini_experiment_set_v1.json` (canonical SHA-256 `131a21bb…`); the v2 execution protocol is `protocols/measurement_contracts/neural_geometry_inkling2_mini_execution_protocol_v2.json` (canonical SHA-256 `2e7afd11…`, reserved run ID `pythia410m-inkling2-mini-localization-20261226-v2`, explicit flag `--authorize-inkling2-experiment-one-shot-v2`). The guarded runner `python -m neural_geometry.inkling2_experiment_runner` was merged in PR #38 (`v0.1.0-mitnc`), and the v2 supersession plus result review in PR #40 (`v0.1.0-mitnc`). The v1 one-shot is preserved and cannot be retried; the v2 one-shot was executed once on 2026-12-26 and is also consumed.


### 6.9 Inkling-2-Mini Model Atlas, full-model capture, module/neuron taps, and OFS bundle (2026-12-27 to 2026-12-28)

**Full-model capture and Inkling Model Atlas.** The same frozen observer frame was extended from 11 sampled visits to all 49 visit states and from the aggregate-only experiment package to a dedicated metadata-only Inkling Model Atlas. Full-model capture v1 (`pythia410m-inkling2-mini-model-atlas-capture-20261227-v1`) ran once on the M1 Max and failed at group 7 after six of 26 groups with `ValueError: metric fidelity is undefined for constant distance ranks`: visit 0 captures the normalized final-token embedding, every structure unit shares the same final-token templates, and the tied pairwise cosine distances are rejected rather than converted into a spurious vector. No package was published; the authorization is consumed and retry under v1 is forbidden. The successor v2 protocol added explicit `ABSTAIN_IDENTICAL_UNIT_STATES` and `ABSTAIN_CONSTANT_DISTANCE_RANKS` states and was executed once successfully, publishing `inkling2-model-atlas-capture-e8696a3d-bd6a-4b30-bed4-8b079ad5c998`: 26 groups × 49 visit states = 1,274 group-visit cells, of which 1,250 are `MEASURED_VECTOR` and 24 are visit-0 `ABSTAIN_IDENTICAL_UNIT_STATES`; repeated-forward determinism was `0.0` across all 49 visit states; the run covered 741 prompts and 12,771 active tokens (model load `4.010 s`, generation `115.638 s`). The Inkling Model Atlas read models v1–v4 are metadata-only `VIEW_ONLY` artifacts at the same observer frame: v2 ingests the 49-visit capture and maps all 49 visit states and 24 layers; v3 adds the module-tap v1 package and diagnostics; v4 adds the long-context module-tap/routing v2 package and diagnostics. The v4 read model was built outside Git from the four real aggregate-only inputs and reports `authority_state: VIEW_ONLY`, `scientific_claim_ready: false`, and no imputed values for abstained or unmeasured visits.[^76]

**Module-tap and MoE-routing captures.** `inkling2_module_tap_runtime.py` and its v2 successor are in-memory, reversible overlays that monkeypatch `Inkling2Layer.__call__`, the instance `_post`/`_post_compiled`/`_post_exact` attributes, and (v2) `Inkling2MoE.route`; they modify no oMLX patch file, so the eight frozen patch SHA-256 digests remain valid. Module-tap v1 ran once on the M1 Max and published `inkling2-module-tap-capture-2a7d4f41-a562-4dfd-9c05-f28b7a0745a4`: 26 groups × 145 tap-visits (49 `visit_entry` + 48 `post_attention` + 48 `post_mlp`) = 3,746 measured vectors, 24 visit-0 abstentions, 52 not-applicable final-readout cells, determinism `0.0`. Module-tap/routing v2 bound the frozen long-context family (`2 prompt sets × 8 prompts = 16 prompts`, each `1,381–1,383` Inkling tokens, all above the `1,024`-token sliding window) and added the final-token top-8-of-128 `moe_routing` aggregate. It ran once and published `inkling2-module-tap-capture-fee7a937-72f8-4c4e-991d-c7af4b81a530`: 285 measured state vectors, 5 visit-0 abstentions, 4 not-applicable cells, 768 routing observations, determinism `0.0` and routing identical across repeats. Diagnostics v1/v2 compute sub-block transitions, loop-pass transitions, attention-kind summaries, identical-prelude checks, the cross-tap wiring invariant `post_mlp(v) == visit_entry(v+1)` (max absolute difference `0.0` over 45 continuing visits), and routing summaries; all are descriptive only (`claim_upgrade: false`, `gate_effect: "none"`).[^77]

**Neuron/head capture v3.** Protocol `neural_geometry_inkling2_module_tap_capture_protocol_v3` (canonical SHA-256 `29a639ba…`, file SHA-256 `004f386e…`, reserved run ID `pythia410m-inkling2-mini-module-tap-capture-20261227-v3`, flag `--authorize-inkling2-module-tap-capture-one-shot-v3`, all authorization flags false) adds four aggregate taps over the same long-context family: `attention_heads`, `expert_contribution`, `attention_rows`, and `mlp_neurons`, on top of the three state taps and `moe_routing`. `inkling2_module_tap_runtime_v3.py` additionally overrides the layer instance `_pre`/`_pre_compiled`/`_pre_exact` and the layer-module global `_softcapped_swiglu`. In the installed oMLX 0.8.9 code `Inkling2Attention.project` returns `gate` with width `24 × 128 = 3072` (per-head-dim, not scalar per head) and `sink` with shape `[B, L, 24]`; the runtime follows that code. The owner-authorized one-shot ran once on the M1 Max on 2026-12-28 (`06:47:30Z` → `07:00:25Z`) after an OpenChamber approval page, exited `0`, and published `inkling2-module-tap-capture-21f3d493-1bb7-4f99-9640-10892fe66053`: 285 measured state vectors, 5 visit-0 abstentions, 4 not-applicable cells, 480 aggregate observations, 2,304 attention-head observations, 2,280 measured and 24 abstained attention-row head observations, 12,288 expert-contribution observations, 96 MLP-neuron visit aggregates and 12,288 per-expert observations, and 768 routing observations; determinism `max_absolute_difference = 0.0`, routing identical and effective route weights identical over 385 tap-visits. The state taps and `moe_routing` are bit-identical to the preserved v2 module-tap/routing package. All 24 attention-row abstentions are on sliding-window visits (max absolute differences `0.0104–0.0309` against the frozen `0.01` tolerance); every full-attention visit passed. The v3 one-shot is consumed and retry is forbidden.[^75]

**M4 OFS scientific bundle and InvariantOS Neural Atlas.** The capture is carried as an additive `neuronHeadCapture` section (proto field `20`) of an OFS `neural-atlas-bundle.v1` fixture, `invariantcomputer/fixtures/neural-atlas-bundle.m4-neuron-head.v1.json` (`569,338` bytes, SHA-256 `e524a1df…`, bundle `stratum-stage0-ofs-l4-inkling2-folio-spine-neuron-head-v3-m4`, digest profile `OFS_BUNDLE_DIGEST_V1_M4_NEURON_HEAD`, canonical manifest `c5d0f5ce…7a01`, 10 receipts, 8 limitations). The Go runtime (`invariantcomputer/runtime/internal/scientificbundle`) and Swift `ICWorkspace` validators both enforce the section and the M4 digest preimage; M1/M2/M3 remain valid under their existing profiles. The InvariantOS Neural Atlas prototype (`worldset-os`) embeds the M4 bundle and renders a per-visit neuron/head profile canvas plus a clickable 48-visit metric film strip on the Horizon workbench; the 2026-12-28 specimen picker (`worldset-os` `tier2-private-ref`) selects the M4 bundle spine, the Model Atlas v4 and v3 folio spines, the neuron/head capture v3 view, and the synthetic 3-tap probe. All surfaces remain `NO_AUTHORITY` / `VIEW_ONLY` and the OFS bundle remains a metadata summary, not new measurement evidence.[^78][^79] The `ofs-runtime` Python attestor (`ofs-runtime` `proprietary-ref`) supports the M1, M2, M3 folio, and M4 neuron/head digest profiles, validates the `folioSpine` and `neuronHeadCapture` sections fail-closed, and allows the Neural Folio and neuron/head capture receipt types at E1.[^83]

**Per-token v4 and OFS streaming (software implemented, not executed).** `docs/plans/inkling2-per-token-v4-and-ofs-streaming-plan-2026-12-28.md` specifies and now implements the next engineering increment. Protocol `neural_geometry_inkling2_module_tap_capture_protocol_v4` (canonical SHA-256 `5ce8f4c172e9df6fa1c81b06f35a585cfbf93fcf9ac526e1b5afaf71c2d9007c`, file SHA-256 `60875732af092abaec190d4040865149593ed64e0fb4a4d3fdab9e5f3fd9ce74`, reserved run ID `pythia410m-inkling2-mini-module-tap-capture-20261228-v4`, flag `--authorize-inkling2-module-tap-capture-one-shot-v4`, all authorization flags false) supersedes the consumed v3 protocol and adds the `position_strata` aggregate tap: 11 bounded position strata per visit (8 equal-width bins + early label prefix positions 0–31 + sliding-window boundary positions `L-1025`..`L-1023` + final token `L-1`), giving `1,056` persisted stratum rows instead of `1,061,376` raw position-visit observations. The observer frame is `inkling2_loop_oq4e_position_stratified_partial_block_sum_v1`, with 9 tap ids and 433 tap-visits per group, and the metric basis is named `inkling_four_observable_vector_v1`. The runtime (`inkling2_module_tap_runtime_v4.py`) reduces per position inside the in-memory hooks without retaining full per-position tensors, and the guarded capture (`inkling2_module_tap_capture_v4.py`) implements protocol validation, position-strata aggregation, and the exact four-file aggregate-only package. The protocol also predeclares an OFS JetStream event stream (`inkling2_ofs_event_stream.py`): one `INKLING2_TAP_VISIT_AGGREGATE` event per (prompt, visit) (`768` events) through a bounded queue (`maxsize = 64`, `5.0 s` backpressure timeout, `ABORT_CAPTURE_FAIL_CLOSED`), subject `ofs.{environmentId}.{tenantId}.events.{eventType.lower()}`, stream `OFS_{ENVIRONMENT}_{TENANT}`, `Nats-Msg-Id = eventId`, JetStream acks, and an event-chain SHA-256 receipt. Fake-runtime tests pass (`7` runtime v4, `7` event stream, `12` capture v4); `uv run ng-run-inkling2-module-tap-capture-v4 --validate-protocol` returns `valid: true` with `execution_authorized: false`. The v4 one-shot has not been executed and is not authorized; no live NATS publish has been exercised.[^80]

---

## 7. Results

### 7.1 RQ1: formal-v1 contract software semantics (E1)

The validated `sno.formal_metrics.v1` implementation returns `protocol_valid: true` and `valid: true` for the frozen reference fixture, with `metric_ids` `["LGD_v1", "LGDisc_v1", "PSE_v1", "PS_v1", "SO_v1"]`, `errors: []`, and `scientific_claim_ready: false` (§4.8). `tests/test_formal_metrics.py` passes 35 tests. The crosswalk to legacy `v0` semantics is validated separately and does not rewrite historical values.[^66] **Ceiling:** E1 software semantics; this establishes no measurement validity on model activations.

### 7.2 RQ2: synthetic known-geometry line (E2, synthetic only)

| Stage / role | Outcome | Key values |
|---|---|---|
| Stage 2D calibration lock | pass | `PS_v1` scale `0.993041401022`; global threshold `0.956320231636`; 1 of 7 candidates passes every frozen control constraint |
| Stage 2E v1 primary (one-shot) | `FAIL_CONTROLS` | 11/12 decisions matched; `line_identity` latent index 0 scored `0.948257770161 < 0.956320231636`; preserving recall `0.75`; reject recall `1.0`; balanced accuracy `0.875`; out-of-library abstention `1.0` |
| Stage 2F2 development (v2) | pass | 12 check cells; min two-sided margin `0.108910005248`; 1,152 cases; 106,368 planned pair observations |
| Stage 2F4 calibration (v2) | pass | scale `0.999439816703`; threshold `0.782257923852` |
| Stage 2F5 primary (v2) | pass | 1,152 cases; min margin `0.083186905060` |
| Stage 2F6 replication (v2) | `PASS_REPLICATION_GATE` | 1,152 cases; min margin `0.087597704689`; 10,000-resample intervals `[1.0, 1.0]` for preserve recall, reject recall, balanced accuracy, out-of-library abstention |
| Stage 2G metric training | pass | `stage2g_metric_training_lock_9d9e7e159ca1da6eb140` |
| Stage 2G calibration | fail | `stage2g_calibration_lock_d45935d44f425f630bd8`; three design problems (non-separable `PS_v1`, non-identifiable distance-only topology target, known-family routing vs OOD detection) |
| Stage 2G v2 development | `FAIL_OPERATIONAL` | `known_geometry_stage2g_v2_development_execution_v1_d3dcb2ca29051b61d52e`; zero MAD in `distance_q50` and `triangle_slack_q10` for every candidate |
| Stage 2G v3 development | `FAIL_DEVELOPMENT_CHECK` | `known_geometry_stage2g_v3_development_execution_v1_c86e1749d7a24ff13523`; LGD check margin `-0.084105444818` after selection margin `0.171150708544`; OOD `0.051587301587 > 0.05` (104/2,016 vs. max 100; binomial upper-tail p ≈ `0.385896629915`) |

**Reading.** The synthetic line did its job: it exercised the gates hard enough to fail them honestly. Stage 2F v2 closes the line/cycle `PS_v1` pilot through independent synthetic replication. Stage 2G failed at calibration and at two successor development roles, and the preserved disposition is `NO_RETRY` with a successor contract decision required. **Ceiling:** synthetic sentinel geometry only; this says nothing about language models. The next gate is a payload-free successor-contract decision, not a retry.

### 7.3 RQ3: G4 v0.4 exact-roster confirmatory result (E2)

The frozen 4-to-4 affine-ridge map predicted the layer-24 formal-v1 vector from the layer-12 vector across the 6 primary groups. Table 1 reports the primary evaluation; Table 2 reports the headline quantities.

**Table 1. G4 v0.4 primary evaluation (per-group normalized RMSE, lower is better).**

| Group (`primary_evaluation`) | Control? | Candidate | Layer-12 persistence | Training mean | Flat ablation | `≤ 0.50` |
|---|---|---:|---:|---:|---:|:---:|
| `clock_hours_shuffled_labels_v0` | Yes | `0.182894` | `0.270406` | `0.630170` | `0.784330` | Yes |
| `clock_hours_v0` | No | `0.373061` | `0.590823` | `1.335309` | `1.187961` | Yes |
| `mod10_residues_shuffled_labels_v0` | Yes | `0.425820` | `0.373013` | `0.696751` | `0.888869` | Yes |
| `mod10_residues_v0` | No | `0.639644` | `0.595309` | `1.722758` | `1.512964` | No |
| `months_offset_addition_multitemplate_answered_shuffled_labels_v0` | Yes | `0.091250` | `0.262346` | `0.704875` | `0.694425` | Yes |
| `months_offset_addition_multitemplate_answered_v0` | No | `0.802221` | `1.767363` | `1.323072` | `2.605033` | No |
| **Macro (all 6)** | **50% structured** | **`0.419148`** | **`0.643210`** | **`1.068822`** | **`1.278931`** | **4/6** |
| **Structured subgroup (3)** | **No** | **`0.604975`** | **`0.984498`** | **`1.460379`** | **`1.768653`** | **1/3** |
| **Control subgroup (3)** | **Yes** | **`0.233322`** | **`0.301922`** | **`0.677266`** | **`0.789208`** | **3/3** |

**Table 2. G4 v0.4 headline gates and diagnostics.**

| Quantity | Value |
|---|---|
| Primary macro normalized RMSE (tolerance) | `0.419148` (≤ `0.50`) |
| Candidate vs. `layer_persistence` | `0.419148` vs. `0.643210` (−34.8%) |
| Candidate vs. `training_mean` | `0.419148` vs. `1.068822` (−60.8%) |
| Candidate vs. `flat_feature_ablation` | `0.419148` vs. `1.278931` (−67.2%) |
| Row target-permutation null ($B = 1000$, seed 73021) | `p = 0.000999`; 0/1000 draws ≤ 0.419148; null mean `1.086914`; p05 `0.754930` |
| Coupled family-block permutation null ($B = 1000$, seed 73021) | `p = 0.000999`; 0/1000 draws ≤ 0.419148; null mean `1.018229`; p05 `0.688804` |
| Direct replay (26 opened groups) | `max_state_abs_err = 0.0`; `max_vec_abs_err = 0.0` |
| Rank checks | `train_input` 4/4 ($\kappa = 5.75$); `train_target` 4/4 ($\kappa = 7.06$); `flat_train` 4/4 ($\kappa = 10.93$) |
| Split firewall | 0 duplicate sequences; 0 cross-split shared prompt texts; replication `4` sealed |
| FLOP accounting | baseline `3.232e11`/query vs. shortcut `1.851e11`/query; break-even `46.65` queries; recurring-60 log gain `+0.099851`; `extrapolated_from_primary_subset = false` |
| Raw per-metric RMSE (normalized error source) | `PSE_v1` `0.0567`; `Spearman_fidelity` `0.1275`; `LGD_v1` `0.2171`; `neighbor_edge_recall` `0.1514`; training IQR of `Spearman_fidelity` `0.1764` |
| Receipt | `receipt_sha256 = 743f26654ea07d3ab594fa433e31757eb39eced4786e5ff5f795fca189d40b4b` |
| `group_records.jsonl` | SHA-256 `63befd1b213bcdb0a3fd208692bdab62935bd32245c79a9bc9e748462877636a` |
| G5 ruling | `ELIGIBLE_FOR_SEPARATE_G5_REAUTHORIZATION` |

**Reading.** The verdict is `confirmatory_pass` on the preregistered primary criterion. The result is an E2 exact-roster result for one model, one query, one observer frame, one affine family, one roster, and one cost profile. It is not a stable region, not transfer, not mechanism, not scaling, not allometry, and not a resonance episode. Two caveats are retained verbatim in every downstream contract: only 4 of 6 primary groups fall within `0.50` (below the legacy v0.3 `5/6` coverage bar), and the 3-group structured primary subgroup scores `0.604975 > 0.50` (it still beats `layer_persistence` `0.984498` by 38.5%, `training_mean` `1.460379` by 58.6%, and `flat_feature_ablation` `1.768653` by 65.8%). The raw per-metric RMSEs are small across all four observables; the structured-subgroup normalized error is amplified by the narrow training IQR of `Spearman_fidelity` (`0.1764`).[^67]

**Invalidation record.** G4 v0.3 is permanently invalidated (`LGD == PSE` target duplication `0.530373`; `compass_octants` cross-split prompt-text leakage `0.560841`; combined `0.592664`) and must not be cited as evidence (§8).

### 7.4 RQ4: G5 v0.6 fixed-map localization result (E2)

The G5 v0.6 one-shot ran once on the M5 Pro (started `2026-12-26T05:08:35.448833Z`, completed `2026-12-26T05:17:15.382446Z`; `pythia410m-g5-localization-20261225-v0.6`, package `g5-scientific-794b42f1-74ec-4ad8-8a91-abc6fe765f03`) and exited with status `0`: `scientific_candidate_found = true`, `candidate_final_token_cell_count = 7`, `record_count = 234`, `cell_count = 9`, `replication_opened = false`, all 16 required conformance checks passing, and `retry_under_same_protocol_authorized = false`. The producer package validator on the M5 Pro returned `valid = true` with the same candidate count. [^68]

**Table 3. G5 v0.6 per-cell localization (9 cells, 26 opened groups, 234 records; tolerance `0.50`, required `4/6`).**

| Cell | Candidate macro err | Groups within 0.50 | Candidate beats all controls | Cost gain | Classification |
|---|---:|---:|---:|---:|---|
| `fixed-gap-12__layer04-to16` | `0.364572` | 4/6 | yes | `0.2631` | `candidate_fixed_map_neighbor` |
| `fixed-gap-12__layer06-to18` | `0.341557` | 5/6 | yes | `0.2631` | `candidate_fixed_map_neighbor` |
| `fixed-gap-12__layer08-to20` | `0.277675` | 5/6 | yes | `0.2631` | `candidate_fixed_map_neighbor` |
| `fixed-gap-12__layer10-to22` | `0.307530` | 5/6 | yes | `0.2631` | `candidate_fixed_map_neighbor` |
| `fixed-target-24__layer08-to24` | `0.306903` | 5/6 | yes | `0.5508` | `candidate_fixed_map_neighbor` |
| `fixed-target-24__layer10-to24` | `0.298408` | 5/6 | yes | `0.4172` | `candidate_fixed_map_neighbor` |
| `fixed-target-24__layer14-to24` | `0.398415` | 4/6 | yes | `0.0808` | `candidate_fixed_map_neighbor` |
| `fixed-target-24__layer16-to24` | `0.422752` | 5/6 | yes | `-0.1424` | `predictive_only_neighbor` |
| `observer-ablation__layer12-penultimate-to24-final` | `0.599954` | 5/6 | yes | `0.2631` | `partial_or_heterogeneous_neighbor` |

Classification counts: `candidate_fixed_map_neighbor` `7`, `predictive_only_neighbor` `1`, `partial_or_heterogeneous_neighbor` `1`. The observer-ablation cell failed the predictive gate because its macro error `0.599954` exceeds `0.50` even though `5/6` groups fall within tolerance; it remains `atlas_scope_expansion_eligible = false` by frozen design. `fixed-target-24__layer16-to24` passed the predictive gate but its `shortcut_gain` is `-0.142382`, so the cost gate fails. In every cell the candidate macro error (`0.277675`–`0.422752`) is below all four controls (source persistence `0.373704`–`0.706547`, training mean `1.054300`–`1.307243`, target permutation `1.090831`–`1.350545`, flat-feature ablation `10171568.26`–`10171569.42`).

**Reading.** G5 v0.6 supports fixed-map localization of the frozen G4 v0.4 map to seven of eight neighboring final-token cells, plus one predictive-only and one partial cell. It does not claim that the whole grid passes, that fresh prompts generalize, or that the four sealed `letters` replication groups replicate. The v0.4 failure, the v0.5 metric-basis diagnosis, and the v0.6 result are all preserved; retry under any of the three protocols is forbidden.

### 7.5 RQ5: Inkling-2-Mini four-observable G4/G5 result (E2)

The Inkling v2 one-shot ran once on the M1 Max (`2026-12-26T19:10:21.835805Z` to `2026-12-26T19:23:11.074805Z`; `pythia410m-inkling2-mini-localization-20261226-v2`, package `inkling2-experiment-041b3531-31e3-49d5-b4bc-2ce80da84916`) and exited `0`. The deterministic replay validator (`--validate-package`) accepts the package exactly with exit `0`: `valid = true`, `group_count = 26`, `cell_count = 9`, `candidate_final_token_cell_count = 9`, `g4_predictive_pass = true`, `g4_primary_macro_error = 0.39248446609602466`, `replication_opened = false`. The run captured 741 prompts and 12,771 active tokens across 26 groups; model load took `4.215 s`, hidden-state generation `104.087 s`, and analysis `0.395 s`; repeated-forward determinism was `0.0` max absolute difference across all 11 captured visits. [^69] The validator compares canonical JSON digests exactly: the byte-identical package replay succeeded on the M1 Max (exit `0`), but replaying it on the M5 Max (macOS 26.5.2, Python 3.12.13, numpy 2.4.5; identical result with numpy 2.3.5) reproduces all stored G4 floats to within `5.773e-15` absolute (`5.719e-13` relative) and the G5 floats to within `6.217e-15` absolute (`6.711e-13` relative) while raising `ValueError: Inkling2 G4 deterministic replay disagrees`; the round-off is host-numeric, not a change in the recorded result. [^70]

**Table 4. Inkling-2-Mini nominal G4-style result using the Inkling four-observable vector (visit 24 final token -> visit 48 final readout).**

| Quantity | Value |
|---|---:|
| Selected penalty / calibration macro error | `0.1` / `0.276038` |
| Primary macro error (tolerance `0.50`) | `0.392484` |
| Primary groups within `0.50` (required `4/6`) | `4/6` |
| Structured / control subgroup macro error | `0.524003` / `0.260966` |
| `same_cell_source_persistence` | `0.620569` |
| `inkling2_training_mean` | `0.539475` |
| `flat_feature_ablation` | `0.522890` |
| Target permutation null (`B = 1000`, seed `73021`) | `p = 0.000999`, mean `0.544342` |
| Coupled family-block permutation null (`B = 1000`, seed `73021`) | `p = 0.001998`, mean `0.544666` |
| `predictive_pass` / `within_tolerance_pass` / `coupled_family_permutation_pass` / `confirmatory_pass` | `true` / `true` / `true` / `true` |

Primary group RMSEs (sorted by group ID): `clock_hours_shuffled_labels_v0` `0.143668`; `clock_hours_v0` `0.604078`; `mod10_residues_shuffled_labels_v0` `0.367188`; `mod10_residues_v0` `0.369318`; `months_offset_addition_multitemplate_answered_shuffled_labels_v0` `0.272042`; `months_offset_addition_multitemplate_answered_v0` `0.598612`.

**Table 5. Inkling-2-Mini G5-style localization (9 cells, tolerance `0.50`, required `4/6`).**

| Cell | Candidate macro err | Groups within 0.50 | Cost gain | Classification |
|---|---:|---:|---:|---|
| `fixed-gap-24__visit08-to32` | `0.355948` | 6/6 | `0.4666` | `candidate_fixed_map_neighbor` |
| `fixed-gap-24__visit12-to36` | `0.379806` | 5/6 | `0.4666` | `candidate_fixed_map_neighbor` |
| `fixed-gap-24__visit16-to40` | `0.356038` | 6/6 | `0.4666` | `candidate_fixed_map_neighbor` |
| `fixed-gap-24__visit20-to44` | `0.310957` | 6/6 | `0.4666` | `candidate_fixed_map_neighbor` |
| `fixed-target-48__visit16-to48` | `0.315535` | 6/6 | `0.7543` | `candidate_fixed_map_neighbor` |
| `fixed-target-48__visit20-to48` | `0.340804` | 6/6 | `0.6207` | `candidate_fixed_map_neighbor` |
| `fixed-target-48__visit28-to48` | `0.341955` | 6/6 | `0.2843` | `candidate_fixed_map_neighbor` |
| `fixed-target-48__visit32-to48` | `0.353504` | 5/6 | `0.0611` | `candidate_fixed_map_neighbor` |
| `observer-ablation__visit24-penultimate-to48-final` | `0.412233` | 4/6 | `0.4666` | `candidate_fixed_map_neighbor` (atlas-ineligible) |

**Reading.** The Inkling-2-Mini run is the first cross-architecture application of the Inkling four-observable observer line: the same 26-group opened roster and the same four observables (`PSE_v1`, `Spearman_fidelity`, `LGD_v1`, `neighbor_edge_recall`; two formal-contract metrics and two experiment-specific observables) produce a nominal confirmatory pass and 9/9 candidate cells. It remains an internal controlled local-model result over the G4 v0.4 roster, so it is E2 and not E3; the prompt roster is not fresh external evidence. The observer states are partial block sums of an oQ4e MLX-quantized looped MoE, not full-precision residual streams. The penultimate-token observer-ablation cell is a candidate but remains atlas-ineligible by frozen design. In every cell the candidate macro error (`0.310957`–`0.412233`) is below all four controls (source persistence `0.427778`–`0.630134`, training mean `0.499026`–`0.713471`, coupled family-block permutation `0.471436`–`0.661468`, flat-feature ablation `0.555315`–`1.149126`). The nominal structured-subgroup macro error is `0.524003 > 0.50` (`clock_hours_v0` `0.604078` and `months_offset_addition_multitemplate_answered_v0` `0.598612` exceed tolerance; `mod10_residues_v0` `0.369318` is within), the same subgroup caveat as G4 v0.4. Four `letters` replication groups remain sealed, and retry under v1 or v2 is forbidden.

**Preserved v1 correction.** The v1 one-shot (`pythia410m-inkling2-mini-localization-20261226-v1`, package `inkling2-experiment-a490c9cb-62cb-4030-b93c-234652f97053`) produced identical G4 candidate metrics and an identical G5 table, but its stored G4 coupled family-block permutation null (`0.137862`) came from a no-op permutation of input and target rows together. The corrected implementation permutes whole family blocks of target rows; its replay gives `p = 0.001998`. The v1 package is preserved and not modified; v2 was executed once with the corrected analyzer so that the published package and replay verifier match exactly.

### 7.6 RQ6: tomographic surrogate observers (E2, diagnostic)

**Table 6. NG-2 tomographic surrogate comparison (120-row Pythia `Z1 → Z2` dataset).**

| Variant | Primary acc | Primary Brier | LOMO acc | LOFO acc | LOPO acc | Max hidden firing rate | Gate passed |
|---|---:|---:|---:|---:|---:|---:|:---:|
| Majority pass rate | `0.5167` | — | — | — | — | — | — |
| Panel-family rate | `0.6167` | — | — | — | — | — | — |
| Role rate (leakage-sensitive) | `0.8500` | — | — | — | — | — | — |
| Baseline MFKAN (MSE) | `0.733333` | `0.213678` | `0.925000` | `0.868750` | `0.850000` | `1.0000` | `false` |
| Explicit BCE MLP baseline | `0.983333` | `0.022678` | `0.975000` | `0.887500` | — | — | reference |
| Bernoulli objective | `0.750000` | `0.245215` | `0.950000` | `0.856250` | `0.816667` | `1.0000` | `false` |
| Bernoulli + nested Platt | `0.733333` | `0.266696` | `0.825000` | `0.837500` | `0.766667` | `1.0000` | `false` |
| Bernoulli + nested isotonic | `0.733333` | `0.240451` | `0.825000` | `0.762500` | `0.816667` | `1.0000` | `false` |
| Firing cap `0.5` / weight `5.0` | `0.733333` | `0.201187` | `0.908333` | `0.912500` | `0.800000` | `0.5625` | `false` |
| Bernoulli + firing cap `0.5`/`5.0` | `0.733333` | `0.264800` | `0.958333` | `0.818750` | `0.816667` | `0.5625` | `false` |
| Bernoulli + L1 `0.01` + cap | `0.733333` | `0.264404` | `0.958333` | `0.825000` | `0.816667` | `0.5625` | `false` |

The escalation gate fails for all seven frozen variants: the best primary accuracy (`0.750000`) is below the leakage-sensitive `role_rate` (`0.850000`), and both grouped baselines are beaten by the explicit BCE MLP (`0.975000` LOMO, `0.887500` LOFO). The NG-2d disposition is `retired_from_tomographic_observer_line_pending_z3`. **Ceiling:** E2 diagnostic on 120 rows; the dataset target is a diagnostic label (`passed_exploratory_gate`), not latent geometry truth, topology recovery, behavior alignment, or intervention validity. The firing-cap mechanism is active (max hidden firing rate `1.0` → `0.5625`), but it does not rescue small-sample probability calibration.

### 7.7 RQ7: Structural Observability v1 and geometry diagnostics (E1/E2, diagnostic)

**Table 7. Four-way Orion/DKM parity readout (root MRR; higher is better).**

| Regime / arm | Root MRR | Top-1 | Top-3 | Surrogate val RMSE | Magnitude RMSE | HF patches saved |
|---|---:|---:|---:|---:|---:|---:|
| Full — legacy `ps_suite` + MLP | `0.2307` | `0.1667` | `0.1667` | `0.1143` | `0.1681` | `0%` |
| Full — SOA v1 + B-spline | `0.8750` | `0.7500` | `1.0000` | `0.0645` | `0.1686` | `0%` |
| Full — SOA v1 + MFKAN | `0.8750` | `0.7500` | `1.0000` | `0.1020` | `0.1703` | `0%` |
| Full — SOA v1 + MFKAN + shadow gate | `0.8750` | `0.7500` | `1.0000` | `0.1020` | `0.1717` | `75.00%` |
| Partial (root-censored + 25% dropout) — legacy | `0.1080` | `0.0000` | `0.0833` | `0.1198` | `0.1607` | `0%` |
| Partial — SOA v1 + B-spline | `0.6264` | `0.5000` | `0.7500` | `0.0854` | `0.1564` | `0%` |
| Partial — SOA v1 + MFKAN | `0.6264` | `0.5000` | `0.7500` | `0.1574` | `0.1580` | `0%` |
| Partial — SOA v1 + MFKAN + shadow gate | `0.6264` | `0.5000` | `0.7500` | `0.1574` | `0.1583` | `48.33%` |

Preserved limits remain: 2D grid localization error `9.65–12.91` cells; `lead_time_mean` `-12.42` to `-13.92` steps. The evidence class is synthetic diagnostic conformance on constructed meshes, not operational superiority.

**Geometry diagnostics (M2-R4).** The fail-closed `geometry_diagnostics_report` validator returns `valid: true`, `gate_count: 7`, `passed: true`. Its three gate families are: (i) topology sentinels — circle `β_1 = 1`, line/tree/destructive-projection `β_1 = 0`; (ii) count stability — bottleneck distances `0.3751862206979226 ≤ 0.7653668647301796` from 8→16 points and `0.19414636337313548 ≤ 0.3901806440322565` from 16→32 points, under the adjacent-chord Hausdorff bound $2\sin(\pi/n_{\text{coarse}})$; (iii) behavior alignment — `rho_geo` matched `0.9855147447400142` versus shuffled `-0.15602857057610592` (minimum `0.5`), with Pearson `0.940484043774143` versus `-0.22004574341208125` on `count = 16` neighbors `4` using Hellinger behavior distance. The report's own limitations state: "Synthetic known-geometry conformance only; no model activations were read" and "rho_geo alignment is a synthetic observer-frame sanity surface, not evidence about any model's behavior manifold." The executable surface registry contains 290 entry points.

### 7.8 RQ8: cross-stack conformance (E1)

| Repository | Commit | Check | Result |
|---|---|---|---|
| `neural-geometry` | sanitized public snapshot | `uv run pytest -q` | `1583 passed` |
| `neural-geometry` | sanitized public snapshot | `uv run python scripts/validate_stage.py no-model` | exit 0 |
| `systems-resonance` | `v0.1.0-mitnc` | `uv run pytest -q` | `223 passed, 8 subtests passed` |
| `neural-stratum` | `tier2-private-ref` | `make check` | `1106 passed`; PASS, `NO_AUTHORITY` |
| `invariantcomputer` | `tier2-private-ref` (`origin/main` worktree) | `go test ./...` (in `runtime/`) | 19 packages: 15 `ok`, 4 no test files |
| `invariantcomputer` | `tier2-private-ref` (`origin/main` worktree) | `make session-integration` | `Test "The supervisor opens a real workspace session and restores one killed runtime" passed` |
| `reliability-instrumentation` | `tier2-private-ref` | `uv run pytest -q` | `242 passed` |
| `reliability-instrumentation` | `tier2-private-ref` | `uv run ruff check src tests` | `All checks passed!` |
| `observer-frame-system` | `proprietary-ref` | `uv run --locked pytest -q`; `uv run --locked python scripts/validate_adapter_removal.py`; `make validate` | `820 passed`; `767 passed` / `PASS`; validate PASS (E1 ceiling) |
| `structural-observability-algorithms` | `v0.1.0-mitnc` | `uv run --offline pytest tests/test_v1_partial_observability.py tests/test_v1_support_credit.py -q` | `7 passed` |

The cross-stack surfaces are conformance-only: OFS adapters are `REFERENCE_ONLY` / `UPSTREAM_EVIDENCE_NOT_INHERITED` / `NO_AUTHORITY`, and the InvariantComputer import rejects E3 claim rungs and raw-payload markers. None of these surfaces inherits evidence from another repository.

### 7.9 RQ9: Inkling-2-Mini 49-visit capture and Inkling Model Atlas (E1)

The v1 full-model capture failed and is preserved (§8, N11). The v2 full-model capture one-shot succeeded on the M1 Max, publishing `inkling2-model-atlas-capture-e8696a3d-bd6a-4b30-bed4-8b079ad5c998` with `26` groups × `49` visit states: `1,250` `MEASURED_VECTOR` and `24` visit-0 `ABSTAIN_IDENTICAL_UNIT_STATES`, determinism `0.0`, `741` prompts and `12,771` active tokens. The Inkling Model Atlas read models v1–v4 are metadata-only `VIEW_ONLY` artifacts (`scientific_claim_ready: false`); the v4 read model binds the preserved v2 experiment package, the full-model capture v2 package, the module-tap v1 package, and the long-context module-tap/routing v2 package. Validation of the v2 read model reported `overlap_vector_max_absolute_difference = 0.0` against the 11 visits of the preserved v2 experiment package and `identical_prelude_identical: true`. No scientific claim is upgraded: this is E1 metadata/read-model conformance.

### 7.10 RQ10: Module-tap and MoE-routing captures (E1)

The v1 module-tap one-shot (`inkling2-module-tap-capture-2a7d4f41-a562-4dfd-9c05-f28b7a0745a4`) recorded 3,746 measured state vectors, 24 abstentions, 52 not-applicable cells and determinism `0.0` across 26 groups × 145 tap-visits. The v2 long-context one-shot (`inkling2-module-tap-capture-fee7a937-72f8-4c4e-991d-c7af4b81a530`) recorded 285 measured state vectors, 5 visit-0 abstentions, 4 not-applicable cells, 768 routing observations (119 of 128 experts selected at least once; 8–15 unique experts per visit; top-8 weight entropy `1.751–2.075`; max selection share `1.0` at every visit) and determinism `0.0`. Diagnostics reported the cross-tap wiring identity `0.0` over 45 continuing visits; for the v1 26-group roster the identical-prelude check was `visit_entry 0.0` while `post_attention 0.850160` and `post_mlp 0.494887` differed; for the v2 long-context family the sliding-window full-coverage visits (38) showed attention transition mean `0.053157` versus MLP `0.076543`, and full-attention visits (8) showed `0.108341` versus `0.049618`. All of these are descriptive RMS differences in unnormalized Inkling four-observable units, not mechanism claims (`claim_upgrade: false`, `gate_effect: "none"`).

### 7.11 RQ11: Neuron/head-level capture v3 (E1)

The v3 one-shot (`pythia410m-inkling2-mini-module-tap-capture-20261227-v3`) exited `0` and published `inkling2-module-tap-capture-21f3d493-1bb7-4f99-9640-10892fe66053`. Validation on both the M1 Max and the preserved M5 Max copy returned `valid: true` with:
- `285` measured state vectors, `5` `ABSTAIN_IDENTICAL_UNIT_STATES`, `4` `NOT_APPLICABLE_FINAL_READOUT`;
- `480` aggregate observations (`240` per group): `2,304` attention-head observations, `2,280` measured / `24` abstained attention-row head observations, `12,288` expert-contribution observations, `96` MLP-neuron visit aggregates and `12,288` per-expert observations, and `768` routing observations;
- determinism `0.0` over `385` tap-visits (145 state + 240 aggregate); state taps and `moe_routing` bit-identical to the v2 module-tap/routing package.

The 24 attention-row abstentions are all on sliding-window visits; abstained head-visits were: positive group visits 0 (heads 2,3,4,12,20), 1 (12,14,15), 4 (6), 6 (19), 13 (22), 24 (5), 37 (21,23); shuffled-control group visits 0 (2,3,4,12,20), 6 (11,15,20,21), 12 (21). Observed maximum absolute differences were `0.0104–0.0309` against the frozen `0.01` tolerance. Full-attention visits had no abstentions. The tolerance was not changed post hoc and abstained cells are never imputed.

Descriptive observations from the stored aggregates (no mechanism claim): at visit 0 the top head by mean gated output norm is head `1` in both groups with maximum mean contribution share `0.083606`; experts selected per visit span `8–13` unique in the positive group and `8–14` in the control; MLP active-neuron means span `4,481.0–4,716.125` (positive) and `4,487.625–4,729.25` (control), with activation entropy means `7.485–7.911` and `7.485–7.915` nats; the visit-0 global top neuron is expert `43`, neuron `45` (`activation_max = 2.640625`, positive in all 8 prompts) in both groups.

The capture is carried as the M4 scientific-bundle section described in §6.9; it establishes no claim above E1.

### 7.12 RQ12: Scientific gate and method alignment reassessment (contract audit)

A 2026-12-28 audit of the Inkling contracts against the implementation found:
- **F1 (High):** `formal_v1_metrics.metric_names = [PSE_v1, Spearman_fidelity, LGD_v1, neighbor_edge_recall]`, while `protocols/metric_contracts/sno_formal_metrics_v1.json` defines `PSE_v1`, `PS_v1`, `SO_v1`, `LGD_v1`, `LGDisc_v1`. Only `PSE_v1` and `LGD_v1` overlap; `Spearman_fidelity` and `neighbor_edge_recall` are experiment-specific, and `PS_v1`, `SO_v1`, `LGDisc_v1` are not computed.
- **F2 (High):** the Inkling vector fits its scale as `dot(expected, observed)/dot(observed, observed)` on the same evaluation pairs, whereas the formal metrics contract forbids evaluation-support scale fitting and requires disjoint calibration support.
- **F3 (Medium-High):** `require_structured_subgroup_beats_all_controls: true` is checked only by the contract loader, not by `analyze_inkling_g4`. The preserved v2 result has structured-subgroup macro error `0.524003 > 0.50`, control-subgroup `0.260966`, and `confirmatory_pass = true` from the overall `0.392484` macro error, `4/6` groups and permutation p-values.
- **F4 (Medium):** the G5 `pocket_candidate_rule` string includes `direct_replay_error<=1e-4`, but no `direct_replay_error` is computed or stored by the Inkling runner/analysis; v2 G5 cells do not contain it.
- **F5 (Medium):** the v3 neuron/head capture is outside any scientific gate (2 groups vs the 26-group G4/G5 roster); its E1 descriptive status is correct.
- **F6 (Medium):** the absolute `0.01` attention-row equivalence tolerance produced `24/2,304` abstentions, all sliding-window.

All 16 audited numeric gate constants match their contracts and all model digests align across the observer and protocols. No frozen contract, package, or gate was changed by the reassessment; the findings constrain interpretation and future protocols only. The v4 capture protocol records `metric_basis_name = "inkling_four_observable_vector_v1"` with the explicit component lists, so future artifacts do not repeat the F1 naming mismatch; the frozen v2/v3 Inkling artifacts keep their original fields.

### 7.13 RQ13: Position-stratified capture v4, OFS JetStream stream, and OFS M3/M4 attestation software (E1)

The v4 increment is software and contract only. Protocol `neural_geometry_inkling2_module_tap_capture_protocol_v4` (canonical SHA-256 `5ce8f4c1…`, file SHA-256 `60875732…`, reserved run ID `pythia410m-inkling2-mini-module-tap-capture-20261228-v4`, flag `--authorize-inkling2-module-tap-capture-one-shot-v4`, all authorization flags false) supersedes the consumed v3 protocol without reopening it. Its `position_strata` tap defines 11 bounded position strata per visit (8 equal-width bins plus `early_label_prefix` at positions 0–31, `window_boundary` at `L-1025`, `L-1024`, `L-1023`, and `final_token` at `L-1`), so `2` groups × `48` visits × `11` strata = `1,056` persisted stratum rows replace `1,061,376` raw position-visit observations. The observer frame is `inkling2_loop_oq4e_position_stratified_partial_block_sum_v1`, with 9 tap ids and 433 tap-visits per group; the metric basis is named `inkling_four_observable_vector_v1`. The runtime (`inkling2_module_tap_runtime_v4.py`) reduces per position inside the in-memory hooks and keeps only small attention-row probe slices; the guarded capture (`inkling2_module_tap_capture_v4.py`) implements protocol validation, position-strata aggregation, and the exact four-file aggregate-only package. The protocol also predeclares the OFS JetStream event stream of §6.9 (`768` events, bounded queue `maxsize = 64`, `5.0 s` backpressure timeout, fail-closed policy, JetStream ack, `Nats-Msg-Id = eventId`, event-chain SHA-256 receipt).

On the attestation side, `ofs-runtime` commit `proprietary-ref` adds the M3 folio (`OFS_BUNDLE_DIGEST_V1_M3_FOLIO`) and M4 neuron/head (`OFS_BUNDLE_DIGEST_V1_M4_NEURON_HEAD`) digest profiles, fail-closed `folioSpine` and `neuronHeadCapture` section validation, and the `NeuralFolioCartographyReceiptV1` and `NeuronHeadCaptureReceiptV1` receipt ceilings at E1; `cd ofs-runtime/runtime && uv run pytest tests/test_scientific_bundle_attestation.py -q` → `64 passed, 1 failed` (the pre-existing `test_adapter_package_requirement_and_core_identity_are_not_poisoned`). `observer-frame-system` commit `proprietary-ref` adds the same two receipt types to the Neural Geometry adapter ceilings at E1; `uv run pytest tests/test_scientific_adapters_v1.py -q` → `48 passed`.

**Reading.** No v4 one-shot has been executed or authorized. The protocol predeclares primary question Q1 (whether, at each of the 48 layer visits, the aggregate attention-head, expert-selection, and MLP-neuron signatures at the concept-label prefix, the sliding-window boundary, and the final token differ between coherent long-context prompts and their matched shuffled-label control) and a candidate family gate over `2,112` statistics with `2^8 = 256` exact sign-flip assignments and smallest attainable p-value `1/257`. Fake-runtime tests pass (`7` runtime v4, `7` event stream, `12` capture v4) and `uv run ng-run-inkling2-module-tap-capture-v4 --validate-protocol` returns `valid: true`, `execution_authorized: false`, `authorization_consumed: false`. No scientific claim is upgraded: this is E1 software conformance, and the attestation additions are conformance-only.

### 7.14 Evidence summary

| Claim | Evidence stage | Key result | Primary artifact |
|---|---|---|---|
| C1 formal-v1 metric contract | E1 | `valid: true`, `protocol_valid: true`, `scientific_claim_ready: false`; 5 metric IDs | `protocols/metric_contracts/sno_formal_metrics_v1.json` |
| C2 evidence discipline | E1 | contracts, split/seed firewalls, one-shot authorization, negative preservation, pin ledger, read-only adapters | `docs/formal-framework.md`; `stack_pin_ledger_v1.json` |
| C3 synthetic known-geometry line | E2 (synthetic) | 2F6 PASS_REPLICATION_GATE (1,152 cases; min margin `0.087597704689`); 2G calibration and v2/v3 development failures preserved | Stage 2F/2G protocol and review files |
| C4 exact-roster reducibility | E2 (exact-roster) | macro nRMSE `0.419148 ≤ 0.50`; p `0.000999` both nulls; 4/6 groups; structured subgroup `0.604975` | `systems-resonance` G4 v0.4 receipt `743f2665…` |
| C5 fixed-map localization | E2 (exact-roster) | G5 v0.6: 7/9 cells `candidate_fixed_map_neighbor`, 1 predictive-only, 1 partial/heterogeneous; 16/16 checks | `neural-geometry` G5 v0.6 package `g5-scientific-794b42f1-74ec-4ad8-8a91-abc6fe765f03`; `docs/reviews/g5-v06-localization-result-review-2026-12-25.md` |
| C6 cross-architecture adaptation | E2 (exact-roster) | Inkling-2-Mini v2: nominal macro `0.392484`, `4/6`, nulls `p = 0.000999` and `0.001998`; 9/9 candidate cells; replay `valid: true` | `inkling2-experiment-041b3531-31e3-49d5-b4bc-2ce80da84916`; `docs/reviews/inkling2-mini-g4-g5-v2-result-review-2026-12-26.md` |
| C7 instruments and diagnostics | E1/E2 diagnostic | NG-2d retired; SOA v1 root MRR `0.8750` vs. `0.2307`; integration conformance | see §6.4–§6.6, §7.6–§7.8 |
| C8 negative results | E2 negative | G6 nullified; G4 v0.3 invalidated; G5 v0.4/v0.5 preserved failures; Inkling v1 coupled-null defect preserved; NG-2 hold; RI v0.15 `not_ready` | see §8 |
| C9 Inkling 49-visit capture and Model Atlas | E1 | full-model capture v2: 26 groups × 49 visits, 1,250 measured, 24 visit-0 abstentions, determinism `0.0`; atlas v1–v4 metadata-only | `inkling2-model-atlas-capture-e8696a3d-bd6a-4b30-bed4-8b079ad5c998`; `docs/plans/inkling2-model-atlas-2026-12-27.md` |
| C10 Module taps and MoE routing | E1 | v1: 3,746 measured, 24 abstained, 52 N/A; v2 long-context: 285 measured, 5 abstained, 4 N/A, 768 routing observations, determinism `0.0` | `protocols/measurement_contracts/neural_geometry_inkling2_module_tap_capture_protocol_v1.json`, `_v2.json` |
| C11 Neuron/head capture v3 | E1 | executed 2026-12-28, exit 0; 480 aggregate observations; 2,280/2,304 attention-row heads measured with 24 sliding-window abstentions; state taps bit-identical to v2 | `inkling2-module-tap-capture-21f3d493-1bb7-4f99-9640-10892fe66053`; `docs/reviews/inkling2-neuron-head-tap-capture-v3-result-review-2026-12-28.md` |
| C12 Gate/method alignment reassessment | contract audit | F1–F6 findings; 16/16 gate constants match; no frozen result changed | `docs/reviews/inkling2-scientific-gate-and-method-alignment-reassessment-2026-12-28.md` |
| C13 Position-stratified capture v4 and OFS JetStream stream software | E1 (software only) | v4 protocol/runtime/capture/event stream implemented; tests `7`/`7`/`12` passed; `--validate-protocol` returns `valid: true`, not authorized; the v4 one-shot was not executed | `protocols/measurement_contracts/neural_geometry_inkling2_module_tap_capture_protocol_v4.json`; `src/neural_geometry/inkling2_module_tap_capture_v4.py`; `src/neural_geometry/inkling2_ofs_event_stream.py` |
| C14 OFS M3/M4 attestation and E1 receipt ceilings | E1 (conformance) | `ofs-runtime` `proprietary-ref` attestor supports M3/M4 profiles and receipt types (`64 passed, 1 failed`, pre-existing); `observer-frame-system` `proprietary-ref` ceilings allow those receipts at E1 (`48 passed`) | `ofs-runtime/runtime/src/ofs_runtime/scientific_bundle_attestation.py`; `observer-frame-system/src/observer_frame_system/adapters/neural_geometry.py` |


---

## 8. Negative Results and Nullifications

The negative results are load-bearing: they are the reason the program's claims are as narrow as they are.

**N1. Stage 2E v1 primary failed.** The one-shot primary evaluation produced a valid `FAIL_CONTROLS` package: 11/12 decisions matched, but `line_identity` latent index 0 scored `PS_v1 = 0.948257770161`, below the frozen `0.956320231636` threshold. Preserving recall `0.75`, reject recall `1.0`, balanced accuracy `0.875`, out-of-library abstention `1.0`. Replication was not read and no threshold was changed. A future protocol would need fresh preregistration and disjoint support.

**N2. Stage 2G calibration failed.** The one-shot calibration lock was consumed and failed (`stage2g_calibration_lock_d45935d44f425f630bd8`). The failure review identified three design problems: non-separable calibration `PS_v1` under one global threshold; a distance-only topology target that the frozen one-global-absolute-threshold adapter cannot reliably identify; and an abstention check that measures deterministic known-family routing rather than observer-derived OOD detection. Stage 2G v1 primary and replication remain unread.

**N3. Stage 2G v2 development failed operationally.** `known_geometry_stage2g_v2_development_execution_v1_d3dcb2ca29051b61d52e` ended as `FAIL_OPERATIONAL` because `distance_q50` and `triangle_slack_q10` have zero median absolute deviation for every candidate (candidate `0.0` also has zero MAD for `graph_edge_density` and `graph_max_degree_fraction`), and the frozen analysis contract requires featurewise positive MAD. No candidate, provisional parameter, support digest, or check result was admitted.

**N4. Stage 2G v3 development failed on a frozen check.** `known_geometry_stage2g_v3_development_execution_v1_c86e1749d7a24ff13523` ran all 4,224 planned cases and repaired the v2 zero-MAD defect, but: the frozen LGD ordering gate produced a check margin of `-0.084105444818` after a positive selection margin of `0.171150708544` (at noise `0.03`, the collapse-to-point control stopped behaving like a maximally destructive distance control because the generator zeroed its coordinates and then added coordinate noise before computing distances); and the OOD check was `0.051587301587` against a `0.05` limit, i.e., 104 recognition errors among 2,016 cases versus a maximum integer count of 100, with a one-sided binomial upper-tail probability of approximately `0.385896629915` at $p = 0.05$. The deterministic gate still correctly fails; the OOD miss is a secondary finite-sample overrun, not a confirmed structural OOD defect. Other v3 check results: topology-class accuracy `1.0`; preserving-frame edge fidelity `1.0`; degree-preserving-rewire edge fidelity `0.5`; partial-observation topology abstention `1.0`; `PS` and `PSE` check margins `+0.022143172444`; provisional `PS` scale `0.999326673515`; `LGD` radius `0.664580774275`; candidate tolerance `0.02`. Disposition: `FAILURE_PRESERVED_SUCCESSOR_DESIGN_NOT_AUTHORIZED`, retry `NO_RETRY`.

**N5. G6 nullified the unique structural-observability claim.** The double-integrator measurement-semantics kill test (protocol `phase-i-double-integrator-measurement-semantics.v0.1`, SHA-256 `d6824113066043dac903e96f8de53ef19fba21a6010a9c5801b0de1374aa837f`, evidence ceiling E2) produced outcome `nullified_by_censored_interval_semantics` and claim disposition `unique_observability_claim_nullified`. On the 48 held-out states (24 viable, 24 unsafe), treating the clipped endpoint as exact produced 18 false certificates among 24 unsafe states; boundary-confidence uncertainty alone removed all 18, and adding oracle-scored structural observability removed no additional unsafe pass:

| Frame | FCR | FNR | Abstain rate | Unsafe FP | Viable FN |
|---|---:|---:|---:|---:|---:|
| Full-state reference | `0.000` | `0.000` | `0.000` | 0 | 0 |
| Legacy point, no guard | `0.750` | `0.000` | `0.000` | 18 | 0 |
| Legacy point, oracle guard | `0.167` | `0.500` | `0.000` | 4 | 12 |
| Censored boundary only, no guard | `0.000` | `0.667` | `0.708` | 0 | 16 |
| Censored all components, no guard | `0.000` | `0.667` | `0.708` | 0 | 16 |
| Censored all components, oracle guard | `0.000` | `0.667` | `0.167` | 0 | 16 |
| Range metadata withheld | `0.750` | `0.000` | `0.000` | 18 | 0 |
| Binary saturation flag | `0.000` | `0.667` | `0.000` | 0 | 16 |

Unique structural-observability rescues = `0`. In the historical R1.3 replay (a prior replay of the double-integrator protocol), legacy point semantics without a guard gave 6 unsafe false certificates and no viable false negatives; the oracle guard gave 0 false certificates and rejected 4 of 21 viable states; both the boundary-only interval frame and the binary saturation flag reproduce the guarded result exactly. The result nullifies the claim that the current structural-observability component uniquely prevents clipping-induced false certificates; it does not nullify the need to represent measurement uncertainty, abstention as a behavior, or observer-frame research in other systems. The adverse result is also important: correct interval semantics reject 16 of 24 viable states (FNR `0.667`).[^71]

**N6. G4 v0.3 was permanently invalidated.** `LGD == PSE` target duplication `0.530373`; `compass_octants` cross-split prompt-text leakage `0.560841`; combined `0.592664`. All dependent G5 v0.2/v0.3 artifacts are permanently retired and must never be cited as evidence. The remediation introduced the v0.4 rank/leakage firewall and AST preflight.[^72]

**N7. NG-2 MFKAN escalation held, then retired.** The explicit BCE MLP baseline outperformed the analytical B-spline MFKAN on every grouped split (LOMO `0.9750` vs. `0.9250`; LOFO `0.8875` vs. `0.8688`), and nested Platt/isotonic calibration made LOMO worse (`0.8250`). All seven frozen variants fail the gate; NG-2d rendered `retired_from_tomographic_observer_line_pending_z3`.

**N8. Reliability-instrumentation specification transmissibility v0.15 preflight is `not_ready`.** The complete synthetic control passes, but the current v0.14 contributor kit is `not_ready` because the upstream normative profile is absent; every outcome abstains with `execution_authorized: false`. This is one reason the independent-replication (E4) line remains blocked.[^73]

**N9. G5 v0.4 failed and G5 v0.5 found no candidate because of a metric-basis swap.** The G5 v0.4 one-shot (`pythia410m-g5-localization-20261224-v0.4`) was consumed on 2026-12-25 and failed after authorization consumption with `ValueError: G5 scientific prompt or pair counts drifted`; the producer counted pairs over source prompts rather than structure distance units, and the repair is `v0.1.0-mitnc`. The successor v0.5 one-shot (`pythia410m-g5-localization-20261225-v0.5`, package `g5-scientific-cd9be85b-b3e1-47f0-955f-ab5dc7cbeb9a`) completed with exit status `2` and zero candidate cells because record generation used the legacy G3R v0 proxy vector `[PS, SO, LGD, PSE]` (`LGD == PSE` in all 234 records; median normalized component-3 z-score up to `+3.67`) instead of the formal-v1 vector used to fit the frozen map. Both are consumed and no-retry; the v0.6 formal-v1 run is the first valid localization (§7.4).

**N10. Inkling v1 stored a no-op coupled family-block permutation null.** The v1 Inkling package (`inkling2-experiment-a490c9cb-62cb-4030-b93c-234652f97053`) recorded `coupled_family_block_permutation_B1000_seed_73021 = 0.137862` because the null permuted input and target rows together; the preserved package is not modified and its G5 table is identical to the corrected replay. The corrected implementation permutes whole `family_component_id` target blocks and gives `p = 0.001998`; the v2 one-shot produced an officially replay-validated package (§7.5).

**N11. Inkling full-model capture v1 failed on tied visit-0 state distances.** The first authorized full-model capture one-shot (`pythia410m-inkling2-mini-model-atlas-capture-20261227-v1`) ran once on the M1 Max and failed at group 7 after six of 26 groups with `ValueError: metric fidelity is undefined for constant distance ranks`. Visit 0 captures the normalized final-token embedding, so every structure unit shares the same final-token templates and the pairwise cosine distances are exactly tied; the run aborted rather than emit a spurious vector. No package was published, the authorization is consumed, and retry under v1 is forbidden. The successor v2 protocol added explicit `ABSTAIN_IDENTICAL_UNIT_STATES` / `ABSTAIN_CONSTANT_DISTANCE_RANKS` states and its one-shot succeeded (1,250 measured vectors, 24 visit-0 abstentions).

**N12. PHF trained MFKAN v0.2 was not promoted (`G2 NOT PROMOTED`).** On the trained MFKAN benchmark, slot-preserving concatenation achieved test and sealed NRMSE `0.0842` and `0.3254`, compared with `0.1029` and `0.4524` for PHF. PHF outperformed weaker static and pooling controls but lost the primary comparison, recoverability correlation was weak, and the learned acquisition policy did not improve mean regret over the cheapest policy. The G2 promotion gate remained closed. (Source: `structural-observability` research monograph `manuscript.md`; `G2Status=NOT_PROMOTED`.)[^81]

**N13. Perceptual Shadows v4.4 passed 1 of 64 strict-gate trials.** The corrected 64-trial strict gate had one pass; after the telemetry RNG repair, that pass identifies only a narrow reverse-causal, PCA, `alpha=0.25` lead, and the broader blended topology+telemetry claim remains blocked by negative average lift against time-permuted telemetry and the best single-channel baseline. The v3 smooth-manifold/Riemann claims are retracted and are not used in this paper. (Source: `structural-observability-experiments/papers/perceptual-shadows/v4/README.md`.)[^82]

**What the negatives narrowed.** Each item changed a claim rather than the record. The program publishes results regardless of outcome: the G6 nullification deleted a unique-safety interpretation, the G4 v0.3 invalidation deleted an earlier confirmatory story, the Stage 2G failures deleted a sooner route to model entry, and the NG-2 results deleted an escalation for the MFKAN surrogate; N11–N13 deleted a visit-0 imputation shortcut, a PHF promotion and a blended Perceptual Shadows claim. The surviving claims are those listed in §7.14.


---

## 9. Discussion

### 9.1 What the evidence supports

The evidence supports nine statements at their stated ceilings. (1) The formal-v1 metric contract has deterministic, fail-closed software semantics and a validation surface (E1). (2) On a deterministic synthetic known-geometry family, the frozen `PS_v1` threshold rule passes primary and independent replication under a preregistered protocol and fails honestly elsewhere (E2, synthetic). (3) On one model, one query, one frame, and one exact roster, a frozen affine-ridge map's layer-12 formal-v1 vector predicts its layer-24 formal-v1 vector better than three frozen controls and both permutation nulls, with a disclosed structured-subgroup caveat (E2, exact-roster). (4) The frozen map localizes to 7 of 9 neighboring cells in G5 v0.6 on Pythia-410M, and the same Inkling four-observable observer pipeline on a second model family, Inkling-2-Mini, yields a nominal confirmatory pass (macro error `0.392484`, structured subgroup `0.524003`) and 9 of 9 candidate cells (E2, exact-roster). (5) The integration surfaces carry real data read-only and reject evidence promotion (E1). (6) The program's gates detect and preserve failures, and those failures prune claims (E2 negative). (7) On the Inkling-2-Mini observer frame, full-model capture v2, module-tap/routing v1/v2, and neuron/head capture v3 are valid aggregate-only E1 packages; the v4 position-stratified capture and OFS JetStream event stream are implemented and fake-runtime validated only; no neuron-, head-, or expert-level mechanism is established. (8) A 2026-12-28 contract audit identifies bounded method-alignment limitations in the Inkling E2 result (F1–F6) without changing any frozen result. (9) The OFS M3/M4 attestation and E1 receipt ceilings are implemented in `ofs-runtime` and `observer-frame-system`; the v4 one-shot is not executed or authorized.

### 9.2 What the evidence does not support

It does not support E3 external benchmark validity, E4 independent replication, or E5 mechanism. It does not support intervention-quality claims, steering claims, cross-model transfer, scaling or allometry claims, a resonance episode, or product readiness. Persistence and behavior-manifold primitives are validated on known geometry only; their behavior on model activations is untested. OME and the observability–intervenability coupling remain unexecuted research directions. The evidence boundary is therefore the line between *software and synthetic instruments that work* and *scientific claims about models*; two internal exact-roster result lines (Pythia-410M G4/G5 and Inkling-2-Mini) cross into the latter, narrowly, and neither is E3. Nor does the evidence support any neuron-, head-, or expert-level mechanism claim: the 2026-12-27/28 Inkling captures remain E1 descriptive aggregates, and the v3 neuron/head capture has no pre-declared scientific gate.

### 9.3 Methodological lessons

1. **Fail-closed gates produce honest failures.** Stage 2E, Stage 2G calibration, and Stage 2G v2/v3 are all failures that a permissive harness could have reported as progress. The gates rejected them with exact numbers and preserved them.
2. **One-shot consumption prevents post-hoc rescue.** Because each split is consumed once and never re-run under the same contract, primary feedback cannot be used to retune thresholds. Stage 2F needed a new versioned contract with fresh seeds, and Stage 2G needed fresh successor contracts.
3. **Negative results narrow the claim space.** The G6 nullification removed a unique-safety story; G4 v0.3's invalidation removed an earlier confirmatory story; NG-2's hold removed an architectural escalation for the MFKAN surrogate. Each negative is a positive statement about what does not work under the tested conditions.
4. **Subgroup heterogeneity must be reported.** The G4 v0.4 aggregate (`0.419148`) hides a structured-subgroup score (`0.604975`) above tolerance and a control-subgroup score (`0.233322`) well below it. Reporting only the macro number would have overstated the result; reporting only the subgroup would hide the control-beating aggregate.
5. **Conformance is not evidence.** The cross-stack adapters and the formal-v1 validation are engineering results; they do not establish scientific validity, and the protocols say so in machine-readable fields (`scientific_claim_ready: false`).
6. **A replay-validated package is the evidence artifact.** The first Inkling package stored a coupled-null p-value (`0.137862`) from a no-op permutation; the corrected replay (`0.001998`) and a superseding one-shot (v2) produced a package the fixed verifier accepts on the host that produced it. The defective package was preserved instead of edited, both one-shots are consumed, and exact replay remains floating-point sensitive across hosts (§9.4).
7. **The contract is not the code.** The 2026-12-28 reassessment found two clauses that were validated in contract loaders but not enforced in analysis (`require_structured_subgroup_beats_all_controls` and the `direct_replay_error` term) and a metric-basis naming/scale-fit mismatch between the Inkling vector and `sno_formal_metrics_v1.json`. A reviewer must compare frozen JSON fields to executable guards, not only to tests that load the JSON.
8. **Payload-free capture needs an observer boundary, not just a filter.** The v3 runtime retains no raw tensors in the package and rejects unknown keys; the M4 bundle carries only a bounded summary under a strict digest profile. The distinction between an aggregate artifact and new evidence is maintained by explicit schema and validators.

### 9.4 Threats to validity

- **Construct validity.** The G4 target is a four-metric formal-v1 vector, and normalized error is sensitive to the train-only median/IQR normalizers: the narrow training IQR of `Spearman_fidelity` (`0.1764`) amplifies normalized structured-subgroup error even though raw per-metric RMSE remains small (`0.0567–0.2171`). The topology term of `SO_v1` is an external attestation input, not an internally validated topology measurement. The NG-2 target is a diagnostic label (`passed_exploratory_gate`), not latent geometry truth. The Inkling nominal target uses the Inkling four-observable vector (two formal-contract metrics and two experiment-specific observables); its captured states are partial block sums of an oQ4e-quantized looped mixture-of-experts, not full-precision residual streams.
- **Internal validity.** Protocols are digest-pinned; G4 v0.4 records zero duplicate prompt sequences, zero cross-split prompt texts, exact direct replay (`0.0` state and vector error), and full-rank matrices. One-shot authorization and consumed-split firewalls remove post-hoc threshold fitting. Residual risk is protocol implementation error; the mitigation is that validators recompute reports from calculation inputs. The Inkling v2 verification consumes a six-file aggregate-only package; the stored G4 and G5 results were reproduced by the replay on the M1 Max host.
- **External validity.** Two model families (Pythia-410M and Inkling-2-Mini), but one shared prompt roster (the 26 opened G4 v0.4 groups), one query type, one layer pair (12→24) or visit pair (24→48) per model, English prompt families, and synthetic geometry only. The Inkling checkpoint is an oQ4e MLX quantization whose captured states are partial block sums, observed through third-party oMLX 0.8.9 patch files bound by eight SHA-256 digests. No cross-model transfer (each model fits its own map) or benchmark generalization is claimed.
- **Statistical conclusion validity.** Permutation nulls with $B = 1000$ have a smallest attainable $p$-value of `0.000999`; the primary evaluation has only six groups, so the `4/6` coverage and subgroup contrasts are low-powered. The bootstrap for Stage 2F uses 10,000 resamples over latent fixture instance seeds; G4 reports direct permutation nulls rather than confidence intervals. The Inkling nominal cell likewise has six primary groups, `4/6` within tolerance, and a structured subgroup (`0.524003`) above tolerance. The v3 neuron/head capture has two prompt groups (8 prompts each) and no pre-declared scientific gate; the v4 protocol's 11-stratum position design uses exact sign-flip permutations (`2^8 = 256` assignments, minimum p-value `1/257`); attention-row equivalence uses an absolute `0.01` tolerance and 24 of 2,304 head-visits abstained in v3. Exact numbers are reported rather than rounded verdicts.
- **Conclusion validity.** All claims are bounded at E1/E2; the program's own evidence ladder forbids upward inheritance. The "observability–intervenability coupling" hypothesis is untested by construction.
- **Numerical reproducibility.** The Inkling replay verifier compares canonical JSON SHA-256 digests exactly. It accepts the v2 package on the M1 Max where it was produced (`valid: true`, exit 0) but raises `ValueError: Inkling2 G4 deterministic replay disagrees` on the M5 Max despite reproducing all stored floats to within `5.773e-15` absolute (`6.217e-15` for G5), because different host numerics perturb the last bits of the ridge solution.

### 9.5 Relation to external literature

SNO is a measurement layer for the questions raised by the neural-geometry and manifold-steering line.[^74] It differs from representation-similarity methods in that the output is a frame-relative, fail-closed contract rather than a comparison statistic: `PSE_v1` is scale-locked on disjoint calibration support, `SO_v1` multiplies four required factors, and `LGD_v1` is a local-pair distortion with an explicit radius. It differs from causal-abstraction work in that it deliberately stops at map fidelity. It shares with calibration and selective-prediction work the demand that a learned observer report calibration, abstention, and out-of-distribution behavior; the NG-2 result is a concrete instance of why that demand matters.

### 9.6 Relation to the prior corpus

This paper consolidates, and does not replace, the writing lineage. The v1.3-alpha monograph and scientific draft established the observer-frame vocabulary, the H1/H2 confirmatory protocol shape (H1–H6 are defined in §11), and negative-control discipline; their `PS`/`SO`/`LGD`/`OME` definitions and thresholds are superseded by the formal-v1 contract (§4), and their commercial/regulatory chapters are preserved as dated predecessors governed by the corpus register. *Toward a Theory of System Resonance* Draft 2.0 contributes the reducibility-first claim ordering and the eight-component episode certificate; its G4 v0.3 numbers are invalid and must be read through G4 v0.4. *Reliability Science Instrumentation* Drafts 0.1/0.4 contribute the instrument/reconstruction certificate and paired-frame comparison; their seven-component resonance form is superseded by the eight-component certificate. *Neural Strata as Observer-Bounded Control Media* v0.2 contributes typed provenance and the authority firewall and remains hash-bound with statuses unevaluated by design. *Knowledge as Replicable Geometry* Draft 2.3 contributes the replication-fidelity framing; its local `PS`/`SO`/`LGD` names are not the formal-v1 metrics. (See Endnote F for the document-level status.)

### 9.7 Compute and cost accounting

The G4 v0.4 cost model is exact FLOP accounting, not wall-clock, energy, memory, or financial accounting: mean baseline `3.232e11` FLOPs/query versus mean shortcut `1.851e11` FLOPs/query, break-even `46.65` queries, and `recurring_60_log_shortcut_gain = +0.099851`, with training overhead `6.441698638019333e12` FLOPs. The model snapshot is 8 files and `1,824,952,788` bytes, run on CPU in `float32`. No cost claim in this paper is a latency or energy claim.

The Inkling cost profile (`inkling2_oq4e_active_parameter_recurring_60_v1`) is also deterministic FLOP-style accounting, not measured operational savings: `active_parameter_count = 3.4e9`, `query_count = 60`, `hidden_size = 2304`, `horizon = 24`. For a cell with source visit $s$ and target visit $t$, the six-group baseline is $\sum_g (2 \cdot 3.4\times 10^9 \cdot \text{active\_tokens}_g \cdot (t-s)/48 + \text{pair\_count}_g \cdot 2304 \cdot 24)$; the six-group shortcut variable cost is $\sum_g (\text{prompt\_count}_g \cdot 2304 + 40) = 525{,}552$ FLOPs; the fixed training overhead is $2 \cdot 3.4\times 10^9 \cdot \text{training+calibration active tokens} = 6.58444\times 10^{13}$ FLOPs; and the reported gain is $\log(10 \cdot \text{baseline}_6 / (\text{overhead} + 10 \cdot \text{shortcut}_6))$. All nine cells pass the cost gate; `shortcut_gain` ranges from `0.061126` (visit 32→48) to `0.754274` (visit 16→48); every cell records `measured_operational_savings = false`.


---

## 10. Limitations

1. All positive results are E1 instruments or E2 internal/synthetic results; there is no E3 external benchmark, no E4 independent replication, and no E5 mechanism anywhere in the program.
2. The model-side positive results cover two model families but one shared roster and internal execution only: G4 v0.4 on Pythia-410M (`0.419148`, `4/6` groups, structured subgroup `0.604975`), G5 v0.6 fixed-map localization on Pythia-410M (`7/9` candidate cells), and Inkling-2-Mini v2 (`0.392484` nominal macro, `4/6`, `9/9` candidate cells). No E3 external benchmark, E4 replication, or E5 mechanism is established, and the four sealed `letters` replication groups remain unopened.
3. Off-Manifold Energy and the observability–intervenability coupling are unimplemented and untested.
4. Persistent-homology and behavior-manifold primitives are validated on known geometry only; behavior on model activations is untested.
5. The SOA v1 parity numbers are from synthetic constructed meshes; the integration surfaces are conformance-only.
6. External anchors in the 2026 Goodfire/Wurgaft/Feucht line are preprints or lab posts and are not independent corroboration of SNO; the `The Geometric Wall` preprint is hypothesis-grade only.
7. Several prior-corpus documents contain superseded metrics, commercial framing, or prohibited phrasing; they are preserved as dated predecessors governed by the 2026-12-25 corpus register rather than edited in place.
8. The Go runtime module in `invariantcomputer` has 19 packages, 15 of which contain tests; the Swift-to-Go integration test covers the runtime supervision session, not the full desktop application.
9. Inkling-2-Mini is an oQ4e MLX quantization observed through third-party oMLX 0.8.9 patch files bound by SHA-256 (8 files); captured visit states are partial block sums entering layer visits, and visits 6, 18, and 30 capture the same prelude state. The Inkling result uses the same 26 opened G4 v0.4 prompt groups as the Pythia results and leaves the four sealed `letters` replication groups unopened.
10. Exact canonical-JSON replay of the Inkling v2 package succeeds on the M1 Max host that produced it but is floating-point sensitive on the M5 Max (max absolute difference `5.773e-15` for G4 and `6.217e-15` for G5), because the verifier compares canonical JSON digests exactly (§9.4).
11. The v3 neuron/head capture and module-tap captures are descriptive E1 aggregate evidence with no pre-declared scientific gate; they are not part of the consumed G4/G5 experiment and cannot be evaluated by `analyze_inkling_g4` or `evaluate_inkling_g5_cells` (2 groups vs 26 groups and 14/6/6 roles).
12. The Inkling `formal_v1_metrics` vector is not the complete formal-v1 contract: only `PSE_v1` and `LGD_v1` are defined there, `Spearman_fidelity` and `neighbor_edge_recall` are experiment-specific, `PS_v1`/`SO_v1`/`LGDisc_v1` are not computed, and the in-sample least-squares scale fit conflicts with the formal contract's prohibition on evaluation-support scale fitting.
13. The Inkling contract field `require_structured_subgroup_beats_all_controls` is not enforced by the analysis; the v2 structured-subgroup macro error is `0.524003 > 0.50` while the control subgroup is `0.260966`. The G5 rule's `direct_replay_error<=1e-4` clause is also not computed or stored.
14. The attention-row equivalence tolerance is an absolute `0.01`; `24/2,304` head-visits abstained, all on sliding-window visits. The tolerance was not tuned after execution and abstained cells were never imputed.
15. The M4 OFS bundle carries a compact summary (top-5 heads/experts/neurons per visit) under the 1 MiB cap; the full 128-expert and 1,152-unit aggregates remain only in the outside-Git package. The `ofs-runtime` attestor supports the M1, M2, M3 folio, and M4 neuron/head digest profiles and the Neural Folio and neuron/head capture receipt types (`proprietary-ref`).
16. Per-token v4 observation and the OFS JetStream event stream are software-implemented and fake-runtime validated only; no live NATS publish has been exercised, the v4 one-shot has not been executed, and no v4 execution is authorized.
17. The InvariantOS Neural Atlas prototype is a read-only static design prototype (`NO_AUTHORITY`), not a shipped product surface.

---

## 11. Falsifiability and Planned Tests

We hypothesize that frame fidelity, as measured by the formal-v1 stack, separates preserved structure from destroyed structure better than chance under held-out conditions and predicts downstream utility. Here is what would falsify us, hypothesis by hypothesis:

| Hypothesis | Falsifier |
|---|---|
| H1: formal-v1 frame fidelity separates preserved from destroyed geometry | Matched destructive controls pass at the rate of positives under a frozen contract (Stage 2F/2G style protocol) |
| H2: the G4 v0.4 reducibility pocket is real but narrow | On the sealed `letters`-family replication groups, opened exactly once under a future authorized contract, the frozen map fails to beat all frozen controls, or subgroup performance collapses below the control floor |
| H3: the formal-v1 fixed-map result localizes across cells and adapts to a second model family | G5-style localization fails in most preregistered cells, or the Inkling four-observable adaptation fails its nominal gate or deterministic replay. Observed: G5 v0.6 7/9 candidate cells; Inkling v2 nominal macro `0.392484` with 9/9 candidate cells and replay accepted; still E2 |
| H4: a surrogate observer can be usefully calibrated for the tomographic diagnostic | A Z3-scale preregistration with authorized grouped support again fails to beat the explicit BCE MLP baseline |
| H5: observability and intervenability are coupled | Once an OME contract and an intervention-quality measurement exist, higher-fidelity frames do not yield lower-cost or lower-collateral intervention paths |
| H6: the Inkling-2-Mini exact-roster pocket survives a fresh prompt distribution | A frozen protocol on prompt groups outside the G4 v0.4 roster fails to reproduce the Inkling nominal pass or reproduces it no better than the frozen controls |
| H7: per-position aggregate signatures separate coherent long-context prompts from shuffled-label controls | In the implemented v4 protocol (not executed), the family-level max-statistic paired sign-flip p-value exceeds `0.05`, or all 2,112 statistics have zero effect; a positive result remains E1 capture, not a mechanism claim |
| H8: streaming the per-visit aggregates to the OFS JetStream path preserves completeness and identity | Any sequence gap (`1..768`), missing JetStream ack, event-chain digest mismatch, forbidden payload marker, or backpressure abort in the fake/runtime tests |

Planned tests in order of readiness: (i) a frozen E3 external-generalization protocol with a fresh prompt distribution outside the consumed G4 roster, at least two disjoint model families (Pythia and Inkling are locally available; a Llama/Qwen-class family via the llama.cpp adapter is optional), the mandatory negative controls, and the persistent-homology/behavior-manifold reports; (ii) the non-LLM `MC_Maze_Small` v0.2 protocol in `neural-observatory` after the ten B0.22 operational decisions; (iii) the sealed `letters`-family replication groups under a separate future contract for H2; (iv) the NG-2d Z3-scale preregistration; (v) the sequential capacity-jump ladder (70M → 160M → 410M) before any larger-model claim; and (vi) an E4 replication kit for the strongest E3 claim and an independent external author; and (vii) the payload-free per-token v4 capture, OFS JetStream streaming sink, and OFS M3/M4 attestation extension specified in `docs/plans/inkling2-per-token-v4-and-ofs-streaming-plan-2026-12-28.md` (software implemented and fake-runtime validated only; the v4 one-shot has not been executed and is not authorized). The existing `ng-build-replication-kit`/`ng-validate-replication-kit` covers only the E1 formal-metric reference contract.

The evidence boundary is: nothing in this program licenses intervention claims, product claims, scaling claims, or cross-model claims. The program publishes results regardless of outcome, and the negative result would still be valuable because it removes frames and interpretations that would otherwise be re-traversed without evidence.

---

## 12. Conclusion

The opening question was whether an observer frame can preserve enough of a neural system's latent geometry to be trusted. The answer, as of December 28, 2026, is narrower than the question: on one frozen frame and exact roster for Pythia-410M, a digest-pinned affine map predicted layer-24 formal-v1 metrics from layer-12 with macro normalized RMSE `0.419148 ≤ 0.50`, beating its frozen controls under two permutation nulls (`p = 0.000999`), while retaining a structured-subgroup score (`0.604975`) above tolerance and `4/6` group coverage. The frozen map localized to 7 of 9 neighboring cells in the G5 v0.6 one-shot (`7` `candidate_fixed_map_neighbor`, `1` predictive-only, `1` partial/heterogeneous), and the same observer pipeline on a second model family, Inkling-2-Mini-oQ4e-mtp, produced a nominal macro error of `0.392484` (`4/6` groups within tolerance; both permutation nulls `p <= 0.05`) and `9/9` candidate cells in a replay-validated v2 package (structured subgroup `0.524003` above tolerance; the four sealed `letters` replication groups remain unopened).

After that result, the Inkling observer line produced valid aggregate-only E1 packages for a 49-visit full-model capture and Model Atlas v1–v4, module-boundary and MoE-routing captures (26 groups, then 16 long-context prompts above the 1024-token sliding window), and a neuron/head-level capture v3 executed on 2026-12-28 (package `inkling2-module-tap-capture-21f3d493-1bb7-4f99-9640-10892fe66053`; 480 aggregate observations; 2,280/2,304 attention-row head observations measured, with 24 sliding-window abstentions at the frozen `0.01` tolerance; determinism `0.0` over 385 tap-visits; state taps and routing bit-identical to v2). These are descriptive E1 captures, not new mechanism claims, and the capture is now carried as the `neuronHeadCapture` section of the M4 OFS scientific bundle (`OFS_BUNDLE_DIGEST_V1_M4_NEURON_HEAD`, canonical manifest `c5d0f5ce…7a01`) validated by the Go and Swift runtimes. A 2026-12-28 reassessment of the gates found that the Inkling four-observable vector includes only two formal-contract metrics, uses an in-sample scale fit that the formal contract forbids, and that two declared G4/G5 clauses are not enforced in code; these findings limit interpretation and were not applied retroactively. Version 4.0 adds only software state: the position-stratified capture v4 and OFS JetStream event stream are implemented and fake-runtime validated only (no v4 execution is authorized), and the OFS M3/M4 attestation and E1 receipt ceilings are in place.

The claim this paper closes with is therefore not that neural systems are observable or that heads and neurons have been explained, but that observability can be *governed as measurement*: frame-relative scores with fail-closed semantics, contracts that cannot quietly re-arm themselves, one-shot splits that cannot be re-run after inspection, and failures kept in the open where they can falsify the program. The evidence boundary is E2 for two exact-roster model lines and synthetic controls; E3 external validity, E4 independent replication, E5 mechanism, and intervention quality remain unestablished and are stated as future tests, not conclusions.

---

## Data and Code Availability

All protocols, contracts, validators, and tests are in the public Invariant Dynamics repositories: `neural-geometry` (commit `v0.1.0-mitnc`), `systems-resonance` (commit `v0.1.0-mitnc`), `neural-stratum` (commit `tier2-private-ref`), `invariantcomputer` (commit `tier2-private-ref`), `reliability-instrumentation` (commit `tier2-private-ref`), `structural-observability-algorithms` (commit `v0.1.0-mitnc`), and `observer-frame-system` (commit `proprietary-ref`). Raw prompted activations, hidden states, logits, distance matrices, and bootstrap arrays are quarantined outside Git under `NG_LAB_ROOT` (`$NG_LAB_ROOT`) or `/tmp`; only metadata-only receipts, manifests, and replay records are in Git. The Pythia model is `EleutherAI/pythia-410m-deduped` at revision `c4fc8d586d62df497f1f9b69d66d3ca419992d3e`; the Inkling model is `Inkling-2-Mini-oQ4e-mtp` (base `thinkingmachines/Inkling-2-Mini`), cached outside Git at `$OMLX_MODELS_DIR/Inkling-2-Mini-oQ4e-mtp` on the M1 Max. The Inkling v1 and v2 aggregate-only packages are outside Git at `~/neural-geometry-lab/runs/2026-12-26-inkling2-mini-g4-g5-v1/package` and `.../v2/package` on the M1 Max, with copies under `$NG_LAB_ROOT/reports/2026-12-26-inkling2-mini-g4-g5-v1` and `...-v2` on the M5 Max; the G5 v0.6 package is outside Git at `$NG_LAB_ROOT/system-resonance/g5/2026-12-25-pythia410m-g5-v0.6/package` on the M5 Pro. Exact reproduction commands for the validators cited in this paper are listed in Appendix A. Version 3.0 adds: `neural-geometry` commit `v0.1.0-mitnc` (module-tap/neuron-head capture v3) and documentation commits `v0.1.0-mitnc` and `v0.1.0-mitnc`; `invariantcomputer` commit `tier2-private-ref` (M4 scientific-bundle section and Swift/Go validation); and `worldset-os` commits `tier2-private-ref` and `tier2-private-ref` (InvariantOS Neural Atlas M4 bundle and visualization). Version 4.0 adds: `neural-geometry` commit `v0.1.0-mitnc` (position-stratified capture v4, OFS JetStream event stream, and the v3.0 LaTeX source); `ofs-runtime` commit `proprietary-ref` (M3/M4 scientific-bundle attestation and receipt ceilings); `observer-frame-system` commit `proprietary-ref` (`NeuralFolioCartographyReceiptV1` and `NeuronHeadCaptureReceiptV1` at E1); and `worldset-os` commit `tier2-private-ref` (Horizon specimen picker). The full-model capture v2 package `inkling2-model-atlas-capture-e8696a3d-bd6a-4b30-bed4-8b079ad5c998`, module-tap v1 package `inkling2-module-tap-capture-2a7d4f41-a562-4dfd-9c05-f28b7a0745a4`, long-context module-tap/routing v2 package `inkling2-module-tap-capture-fee7a937-72f8-4c4e-991d-c7af4b81a530`, and neuron/head capture v3 package `inkling2-module-tap-capture-21f3d493-1bb7-4f99-9640-10892fe66053` are outside Git on the M1 Max and copied under `$NG_LAB_ROOT/reports/` (the v3 copy is `$NG_LAB_ROOT/reports/2026-12-28-inkling2-module-tap-capture-v3/package`). The M4 scientific bundle fixture is `invariantcomputer/fixtures/neural-atlas-bundle.m4-neuron-head.v1.json` and is mirrored at `$NG_LAB_ROOT/reports/2026-12-28-inkling2-module-tap-capture-v3/neural-atlas-bundle.m4-neuron-head.v1.json`.

## Ethics and Broader Impact

This work is interpretability measurement infrastructure, and it is deliberately narrow: it produces no steering, intervention, medical, biological, or safety claims. Interpretability and representation geometry are dual-use: a map of internal structure can support monitoring and can also support manipulation. The program's response is procedural rather than rhetorical: all integration surfaces are `VIEW_ONLY` with `Act: DISABLED`; all interventions are analysis-only behind explicit gates; every contract holds authorization flags false until a separate explicit owner decision; every result carries an evidence stage; and negative results are published alongside positive ones. No personal data or human-subject data was collected. The main societal risk of over-claiming in interpretability is mitigated here by machine-readable claim classifications (`scientific_claim_ready: false`, `claim_classification: ...not_sno_validity`) and by retaining failures as first-class artifacts.


---

## Notes

[^1]: This is the opening motif of the program's v1.3-alpha monograph line. For the formal statement that a projection can destroy distance and neighborhood structure while leaving a high-variance linear direction, see §3 and §4.2 below. The term *projection shadow* is repo-defined for SNO and is not a standard term from outside this program.

[^2]: Goodfire, "The World Inside Neural Networks," research agenda, 2026, https://www.goodfire.ai/research/the-world-inside-neural-networks. Cited here as an external agenda statement, not as evidence for any internal claim.

[^3]: Daniel Wurgaft et al., "Manifold Steering Reveals the Shared Geometry of Neural Network Representation and Behavior," arXiv:2605.05115 (2026), https://arxiv.org/abs/2605.05115; see also Goodfire, "Steering Along Manifolds to Control Neural Networks," explainer, https://www.goodfire.ai/research/manifold-steering. The paper is a preprint; its results are reported evidence, not independently replicated in this program.

[^4]: J. Engels, E. J. Michaud, I. Liao, W. Gurnee, and M. Tegmark, "Not All Language Model Features Are One-Dimensionally Linear," arXiv:2405.14860 (2024; ICLR 2025), https://arxiv.org/abs/2405.14860.

[^5]: Fabian Feucht et al., "Arithmetic in the Wild: Llama Uses Base-10 Addition to Reason About Cyclic Concepts," arXiv:2605.01148 (2026), https://arxiv.org/abs/2605.01148; see also Goodfire, "A Geometric Calculator Inside a Neural Network," 2026, https://www.goodfire.ai/research/a-geometric-calculator.

[^6]: Hoagy Cunningham, Aidan Ewart, Logan Riggs, Robert Huben, and Lee Sharkey, "Sparse Autoencoders Find Highly Interpretable Features in Language Models," in *International Conference on Learning Representations (ICLR)*, 2024, arXiv:2309.08600, https://arxiv.org/abs/2309.08600.

[^7]: Neural Geometry repository (Invariant Dynamics Holdings LLC), `writing/corpus-review-and-update-register-2026-12-25.md`, commit sanitized public snapshot, https://github.com/InvariantDynamics/neural-geometry-mitnc. The register records, document by document, what remains valid, what is superseded, and what remediation is deferred to the owner.

[^8]: Been Kim, Martin Wattenberg, Justin Gilmer, Carrie Cai, James Wexler, Fernanda Viégas, and Rory Sayres, "Interpretability Beyond Feature Attribution: Quantitative Testing with Concept Activation Vectors (TCAV)," in *Proceedings of the 35th International Conference on Machine Learning*, PMLR 80 (2018): 2668–2677, https://proceedings.mlr.press/v80/kim18d.html.

[^9]: Kiho Park, Yo Joong Choe, and Victor Veitch, "The Linear Representation Hypothesis and the Geometry of Large Language Models," arXiv:2311.03658 (2023), https://arxiv.org/abs/2311.03658.

[^10]: Alexander Matt Turner, Lisa Thiergart, Gavin Leech, David Udell, and Monte MacDiarmid, "Activation Addition: Steering Language Models Without Optimization," arXiv:2308.10248 (2023), https://arxiv.org/abs/2308.10248; Andy Zou, Long Phang, Jason Wang, et al., "Representation Engineering: A Top-Down Approach to AI Transparency," arXiv:2310.01405 (2023), https://arxiv.org/abs/2310.01405. Earlier latent-steering and controlled-generation predecessors include Archit Subramani, Nivedita Suresh, and Matthew E. Peters, "Extracting Latent Steering Vectors from Pretrained Language Models," in *Findings of the Association for Computational Linguistics: ACL 2022* (2022): 669–679, https://arxiv.org/abs/2205.05124; and Sumanth Dathathri et al., "Plug and Play Language Models: A Simple Approach to Controlled Text Generation," in *International Conference on Learning Representations (ICLR)*, 2020, https://openreview.net/forum?id=H1edEyBKDS.

[^11]: Cunningham et al., "Sparse Autoencoders Find Highly Interpretable Features in Language Models," arXiv:2309.08600. The sparse-coding lineage includes Bruno A. Olshausen and David J. Field, "Emergence of Simple-Cell Receptive Field Properties by Learning a Sparse Code for Natural Images," *Nature* 381 (1996): 607–609, https://doi.org/10.1038/381607a0; and Nelson Elhage et al., "Toy Models of Superposition," Transformer Circuits Thread (Anthropic), 2022, https://transformer-circuits.pub/2022/toy_model/index.html.

[^12]: Leland McInnes, John Healy, and James Melville, "UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction," arXiv:1802.03426 (2018), https://arxiv.org/abs/1802.03426.

[^13]: Goodfire, "The World Inside Neural Networks," 2026, https://www.goodfire.ai/research/the-world-inside-neural-networks.

[^14]: Wurgaft et al., "Manifold Steering Reveals the Shared Geometry of Neural Network Representation and Behavior," arXiv:2605.05115; Goodfire, "Steering Along Manifolds to Control Neural Networks," https://www.goodfire.ai/research/manifold-steering.

[^15]: Engels et al., "Not All Language Model Features Are One-Dimensionally Linear," arXiv:2405.14860.

[^16]: Feucht et al., "Arithmetic in the Wild," arXiv:2605.01148.

[^17]: Eslam Zaher, Maciej Trzaskowski, Quan Nguyen, and Fred Roosta, "The Geometric Wall: Manifold Structure Predicts Layerwise Sparse Autoencoder Scaling Laws," arXiv:2605.09887 (2026), https://arxiv.org/abs/2605.09887. This is an unreviewed preprint; it is cited only as a hypothesis-grade external anchor.

[^18]: Nikolaus Kriegeskorte, Marieke Mur, and Peter Bandettini, "Representational Similarity Analysis – Connecting the Branches of Systems Neuroscience," *Frontiers in Systems Neuroscience* 2 (2008): 4, https://doi.org/10.3389/neuro.06.004.2008.

[^19]: Simon Kornblith, Mohammad Norouzi, Honglak Lee, and Geoffrey Hinton, "Similarity of Neural Network Representations Revisited," in *Proceedings of the 36th International Conference on Machine Learning*, PMLR 97 (2019): 3519–3529.

[^20]: SueYeon Chung and L. F. Abbott, "Neural Population Geometry: An Approach for Understanding Biological and Artificial Neural Networks," *Current Opinion in Neurobiology* 70 (2021): 137–144, https://doi.org/10.1016/j.conb.2021.10.010.

[^21]: Joshua B. Tenenbaum, Vin de Silva, and John C. Langford, "A Global Geometric Framework for Nonlinear Dimensionality Reduction," *Science* 290, no. 5500 (2000): 2319–2323, https://doi.org/10.1126/science.290.5500.2319.

[^22]: Ronald R. Coifman and Stéphane Lafon, "Diffusion Maps," *Applied and Computational Harmonic Analysis* 21, no. 1 (2006): 5–30, https://doi.org/10.1016/j.acha.2006.04.006.

[^23]: Shun-ichi Amari and Hiroshi Nagaoka, *Methods of Information Geometry*, Translations of Mathematical Monographs 191 (Providence, RI: American Mathematical Society, 2000); A. Bhattacharyya, "On a Measure of Divergence Between Two Statistical Populations Defined by Their Probability Distributions," *Bulletin of the Calcutta Mathematical Society* 35 (1943): 99–109.

[^24]: Herbert Edelsbrunner, David Letscher, and Afra Zomorodian, "Topological Persistence and Simplification," *Discrete & Computational Geometry* 28 (2002): 511–533, https://doi.org/10.1007/s00454-002-2885-x; Afra Zomorodian and Gunnar Carlsson, "Computing Persistent Homology," *Discrete & Computational Geometry* 33 (2005): 249–274, https://doi.org/10.1007/s00454-004-1146-y.

[^25]: Gunnar Carlsson, "Topology and Data," *Bulletin of the American Mathematical Society* 46, no. 2 (2009): 255–308, https://doi.org/10.1090/S0273-0979-09-01249-x.

[^26]: Gurjeet Singh, Facundo Mémoli, and Gunnar Carlsson, "Topological Methods for the Analysis of High Dimensional Data Sets and 3D Object Recognition," in *Eurographics Symposium on Point-Based Graphics* (2007): 91–100, https://doi.org/10.2312/SPBG/SPBG07/091-100.

[^27]: Amari and Nagaoka, *Methods of Information Geometry*; Bhattacharyya, "On a Measure of Divergence."

[^28]: S. Kullback and R. A. Leibler, "On Information and Sufficiency," *Annals of Mathematical Statistics* 22, no. 1 (1951): 79–86, https://doi.org/10.1214/aoms/1177729694.

[^29]: Chuan Guo, Geoff Pleiss, Yu Sun, and Kilian Q. Weinberger, "On Calibration of Modern Neural Networks," in *Proceedings of the 34th International Conference on Machine Learning*, PMLR 70 (2017): 1321–1330.

[^30]: Yonatan Geifman and Ran El-Yaniv, "Selective Classification for Deep Neural Networks," in *Advances in Neural Information Processing Systems* 30 (2017): 4878–4887.

[^31]: John Platt, "Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods," in *Advances in Large Margin Classifiers*, ed. Alexander J. Smola et al. (Cambridge, MA: MIT Press, 1999), 61–74.

[^32]: Floris Takens, "Detecting Strange Attractors in Turbulence," in *Dynamical Systems and Turbulence, Warwick 1980*, Lecture Notes in Mathematics 898 (Berlin: Springer, 1981), 366–381, https://doi.org/10.1007/BFb0091924; Tim Sauer, James A. Yorke, and Martin Casdagli, "Embedology," *Journal of Statistical Physics* 65 (1991): 579–616, https://doi.org/10.1007/BF01053745.

[^33]: Atticus Geiger, Hanson Lu, Thomas Icard, and Christopher Potts, "Causal Abstractions of Neural Networks," in *Advances in Neural Information Processing Systems* 34 (2021), arXiv:2106.02997, https://arxiv.org/abs/2106.02997.

[^34]: Turner et al., "Activation Addition"; Zou et al., "Representation Engineering."

[^35]: Patrick Queiroz Da Silva, Hari Sethuraman, Dheeraj Rajagopal, Hannaneh Hajishirzi, and Sachin Kumar, "Steering off Course: Reliability Challenges in Steering Language Models," in *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics* (2025): 19856–19882, https://aclanthology.org/2025.acl-long.974/, https://arxiv.org/abs/2504.04635.

[^36]: Neural Geometry repository, `docs/formal-framework.md`, commit sanitized public snapshot, https://github.com/InvariantDynamics/neural-geometry-mitnc. The frame tuple and the requirement that every artifact carry its frame declaration are defined there. This is an internal convention, not a borrowed standard.

[^37]: Wurgaft et al., "Manifold Steering," arXiv:2605.05115; Goodfire, "Steering Along Manifolds," explainer.

[^38]: The evidence-stage definitions are recorded in `docs/research-charter.md` and the repository validation docs (`docs/validation.md`, commit sanitized public snapshot). They are used throughout the Neural Geometry, Systems Resonance, and Reliability Instrumentation repositories. The ladder is a claim-control device, not a statistical confidence scale.

[^39]: Neural Geometry repository, `protocols/metric_contracts/sno_formal_metrics_v1.json` and `docs/formal-framework.md`, commit sanitized public snapshot, https://github.com/InvariantDynamics/neural-geometry-mitnc. The frozen protocol's `limitations` array states: "software semantics and deterministic reference contract only; not scientific metric validation"; "no v0 metric value may be converted into or promoted as a v1 metric value"; "the topology component consumes a bound external adapter attestation and does not validate its source report"; and "a high score is frame-relative and does not establish topology, mechanism, behavior alignment, or safety."

[^40]: `docs/formal-framework.md` (commit sanitized public snapshot) defines `LGD_v1` and `LGDisc_v1` and treats OME only as part of the intervention-path discussion (`E(\gamma) = \int [\dot{\gamma}^T g \dot{\gamma} + \lambda V_{\mathrm{off}}(\gamma) + \mu\,\mathrm{LGDisc}(\gamma)]\,dt`). There is no `sno.formal_metrics.v1` entry for OME, and no implementation is registered among the 290 package entry points.

[^41]: The validation output fields `valid: true`, `protocol_valid: true` and `scientific_claim_ready: false` were produced by the command shown in §4.8 on 2026-12-25 in the `neural-geometry` worktree at commit sanitized public snapshot. `tests/test_formal_metrics.py` is the contract test file; its pass is E1 software semantics.

[^42]: Neural Geometry repository, `docs/research-charter.md` and `docs/validation.md`, commit sanitized public snapshot. The ladder's operational rule is that a valid measurement artifact still has no authority beyond the stage named in its own contract.

[^43]: `protocols/metric_contracts/sno_formal_metrics_v1.json` is one example of a frozen contract; the `protocols/measurement_contracts/` directory holds the Stage 2 known-geometry family (protocol, generator spec, analysis spec, calibration lock, and Stage 2G v2/v3 successor contracts), the NG-2d decision contract, and the G5-related bindings.

[^44]: The G4 v0.4 split summary is recorded in `artifacts/reference/neural-geometry-pythia410m-g4-primary.v0.4/receipt.json` (`split_summary.cross_split_shared_prompt_texts: 0`, `split_summary.duplicate_prompt_sequences: 0`, `split_summary.role_counts: {shortcut_training: 14, shortcut_calibration: 6, primary_evaluation: 6, replication: 4}`) in the `systems-resonance` repository at commit `v0.1.0-mitnc`.

[^45]: See the one-shot execution flags documented in `docs/validation.md` (Inkling-2-Mini and G5 sections at commit `v0.1.0-mitnc`; earlier flags at commit sanitized public snapshot). Contracts refuse to run until an explicit authorization flag and an absent outside-Git output path are supplied; each reported one-shot run consumed its authorization once and is no-retry.

[^46]: Negative result packages are preserved by digest: for Stage 2G, `stage2g_metric_training_lock_9d9e7e159ca1da6eb140` (pass), `stage2g_calibration_lock_d45935d44f425f630bd8` (fail), `known_geometry_stage2g_v2_development_execution_v1_d3dcb2ca29051b61d52e` (`FAIL_OPERATIONAL`), and `known_geometry_stage2g_v3_development_execution_v1_c86e1749d7a24ff13523` (`FAIL_DEVELOPMENT_CHECK`).

[^47]: Neural Geometry repository, `protocols/governance/stack_pin_ledger_v1.json`, commit sanitized public snapshot; the ledger is validated by `tests/test_stack_pin_ledger.py` and refreshed in the M2 Wave S3 governance commit `v0.1.0-mitnc`.

[^48]: The OFS adapter surface is in `observer-frame-system` at commit `proprietary-ref`; the Neural Stratum bridge is at `neural-stratum` commit `tier2-private-ref` (reached after the stage0b receipt refresh at `tier2-private-ref`); the InvariantComputer import is at commit `tier2-private-ref` with the chain-produced fixture binding at `tier2-private-ref`. None of these adapters is an evidence source for another repository.

[^49]: Stage 2A–2D contracts are under `protocols/measurement_contracts/` in `neural-geometry` (commit sanitized public snapshot), with the validation commands in `docs/validation.md`. The 2D lock's selected scale and threshold are recorded in `docs/plans/project-assessment-and-next-stage-validation-trajectory-2026-07-13.md` and the Stage 2D calibration-lock validation commands.

[^50]: The Stage 2G numbers are from the preserved reviews `docs/reviews/stage2g-known-geometry-calibration-failure-review-2026-08-02.md`, `docs/reviews/stage2g-v2-development-operational-failure-review-2026-08-03.md`, and `docs/reviews/stage2g-v3-development-failure-review-2026-08-04.md` in `neural-geometry` commit sanitized public snapshot. The v3 source commit is `v0.1.0-mitnc`; its manifest SHA-256 is `aadb9774caa22abfc4f840b62c8ea0da584c34edfb17edb9cfe36e1ea18593ce`. The v3 review's disposition is `FAILURE_PRESERVED_SUCCESSOR_DESIGN_NOT_AUTHORIZED` with retry disposition `NO_RETRY`.

[^51]: `artifacts/reference/neural-geometry-pythia410m-g4-primary.v0.4/receipt.json` in `systems-resonance` commit `v0.1.0-mitnc`, `model` object: `{"device":"cpu","exact_file_count":8,"model_id":"EleutherAI/pythia-410m-deduped","offline_local_files_only":true,"precision":"float32","revision":"c4fc8d586d62df497f1f9b69d66d3ca419992d3e","total_size_bytes":1824952788}`. The Pythia suite is described in Stella Biderman et al., "Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling," arXiv:2304.01373 (2023), https://arxiv.org/abs/2304.01373.

[^52]: `systems-resonance` `docs/research/neural-geometry-g4-primary-result-v0.4.md` and `receipt.json` `split_summary`, commit `v0.1.0-mitnc`. The remediation source commit is `v0.1.0-mitnc` and the Systems Resonance base commit in the receipt's `source_bindings` is `v0.1.0-mitnc`.

[^53]: The permutation-null values are in `receipt.json`: row null `empirical_p_value = 0.000999000999000999`, `mean_macro_error = 1.0869139058594819`, `p05_macro_error = 0.7549300994816943`, `n_draws = 1000`, `seed = 73021`; coupled family-block null `empirical_p_value = 0.000999000999000999`, `mean_macro_error = 1.0182288264129926`, `p05_macro_error = 0.6888041474798628`, `n_draws = 1000`, `seed = 73021`, `calibration_family_block_count = 3`, `train_family_block_count = 6`. With zero of 1,000 draws at or below the observed value, the smallest attainable empirical p-value is $1/(B+1) = 0.000999$.

[^54]: `systems-resonance` `docs/research/neural-geometry-g4-primary-result-v0.4.md`, commit `v0.1.0-mitnc`; the receipt's `overall_g4_v04_verdict` is `PASS`, `overall_g4_v04_passed` is `true`, `g5_ruling` is `ELIGIBLE_FOR_SEPARATE_G5_REAUTHORIZATION`, and `replication_opened` is `false` in `split_summary`. The receipt's integrity is SHA-256 content binding, not a cryptographic signature.

[^55]: `systems-resonance` `docs/research/neural-geometry-g5-fixed-map-localization-preregistration-v0.4.md` and `protocols/neural-geometry-pythia410m-g5-fixed-map-localization-preregistration.v0.4.json`, commit `v0.1.0-mitnc` (preregistration introduced at `v0.1.0-mitnc`). Validator output on 2026-12-25: `{"evidence_stage":"E1","execution_authorized":false,"frozen_coefficient_matrix_sha256":"4356cc72…","frozen_normalizer_sha256":"c98aa0ab…","g4_v04_receipt_verified":true,"measurement_cell_count":9,"observation_count":234,"opened_group_count":26,"protocol_id":"pythia410m-g5-fixed-map-localization-preregistration.v0.4","schema_version":"system-resonance-neural-g5-v04-preflight-validation.v1","status":"valid_but_blocked_pending_one_shot_authorization","structured_primary_subgroup_caveat_nrmse":0.6049751719986644,"valid":true}`.

[^56]: `systems-resonance` `docs/research/neural-geometry-g5-fixed-map-localization-execution-consumer-binding-v0.4.md`, commit `v0.1.0-mitnc` (branch commit `v0.1.0-mitnc`). The validator prints `reconciliation_item_ids: ["authorization-arming","design-protocol-identity","record-roster-v04","retired-readiness-predecessor"]`, `producer_commit: "v0.1.0-mitnc"`, `producer_files_verified: false`, `producer_git_ancestry_verified: false`, and `sealed_replication_group_count: 4`.

[^57]: `systems-resonance` `docs/research/neural-geometry-g5-fixed-map-localization-execution-consumer-binding-v0.4.md` (commit `v0.1.0-mitnc`); validator `system-resonance-validate-neural-g5-v04-execution --repo-root .` output on 2026-12-25 includes `"reconciliation_item_ids": ["authorization-arming","design-protocol-identity","record-roster-v04","retired-readiness-predecessor"]` and `"sealed_replication_group_count": 4`.

[^58]: `neural-geometry` `docs/tomographic-mfkan-ng2-evaluation-20261224.md` (commit sanitized public snapshot); the raw comparison JSON is outside Git at `$NG_LAB_ROOT/reports/2026-12-24-ng2-bspline-mfkan-evaluation/tomographic_mfkan_comparison.json` (SHA-256 `4529584b454210a68bf56f42c4595790e6489e0af86b477c98a1cf3e8ab8afb7`).

[^59]: `neural-geometry` `docs/tomographic-mfkan-sparsity-ablation-20261224.md` (commit sanitized public snapshot); the raw comparison JSON is outside Git at the same report directory (`mfkan_sparsity_comparison.json`, SHA-256 `6516bf49c0c5c87d4ef2ffff177014bfb1033bf43a24f924797bc460b7215ec0`). The firing-cap mechanism is active (max hidden firing rate `1.0` → `0.5625`), but calibration on a 120-row dataset does not rescue the gate.

[^60]: `neural-geometry` `protocols/measurement_contracts/tomographic_mfkan_ng2d_decision_v0.json` and `src/neural_geometry/tomographic_mfkan_ng2d_decision.py`, commit sanitized public snapshot; the disposition receipt is preserved outside Git at `reports/2026-12-24-ng2-bspline-mfkan-evaluation/ng2d_disposition_receipt.json` (SHA-256 `ddebf7d10d5963e99d9332461a3e8189f67f27841c4db09edb982bfc323e77ae`).

[^61]: `neural-geometry` `docs/reports/ADE-STE-001-research-body-and-stack-status-report-2026-12-24.md`, §5.3 (commit sanitized public snapshot); the parity readout is under `distributed-knowledge-mesh/benchmarks/orion_dkm_parity/artifacts/wave_s1_4way/`. The SOA v1 suite is validated with `uv run pytest tests/test_v1_partial_observability.py tests/test_v1_support_credit.py -q` in `structural-observability-algorithms` at commit `v0.1.0-mitnc`.

[^62]: `neural-geometry` `docs/reports/ADE-STE-001-research-body-and-stack-status-report-2026-12-24.md`, §5.4 (commit sanitized public snapshot); OFS repository commit `proprietary-ref`; `observer-frame-system` commit `proprietary-ref` (`NeuralFolioCartographyReceiptV1` and `NeuronHeadCaptureReceiptV1` at E1, `tests/test_scientific_adapters_v1.py` 48 passed).

[^63]: `neural-stratum` commit `tier2-private-ref`; bridge commit `tier2-private-ref`. The chain exporter test is `tests/test_neural_atlas_bundle_export.py`; the Stage 0B readiness receipt was regenerated after the change. `make check` output ends with `1106 passed in 133.38s (0:02:13)` and PASS lines ending in `NO_AUTHORITY`.

[^64]: `invariantcomputer` commit `tier2-private-ref` (chain fixture) and `tier2-private-ref` (import), checked out at `invariantcomputer/.worktrees/roadmap-20261224/invariantcomputer`; `docs/NEURAL_ATLAS_SCIENTIFIC_BUNDLE_IMPORT.md` states that consumer-side proofs live in `runtime/internal/scientificbundle/import_test.go` (chain-aware fixture assertions) and `import_chain_test.go` (14 tamper rejections), and that the Swift supervisor integration (`make session-integration`) imports the fixture read-only through the real runtime.

[^65]: `reliability-instrumentation` commits `v0.1.0-mitnc`, `v0.1.0-mitnc`, and merge `tier2-private-ref`, on `origin/main`; `src/reliability_instrumentation/mof_adapter_v1.py`, `src/reliability_instrumentation/structural_ablation.py`, and `src/reliability_instrumentation/schemas/structural_ablation_report.v0.6.schema.json`. The previous frozen report digest was `8b2c8655d21c8e0f233dd7c6c412f067073f672656256b938ff23ed018a73227`.

[^66]: The compatibility crosswalk is generated and validated with `uv run ng-sno-metric-crosswalk --repo-root . --output /tmp/ng-stage0a-metric-semantics/crosswalk.json` and `uv run ng-validate-sno-metric-crosswalk --crosswalk /tmp/ng-stage0a-metric-semantics/crosswalk.json`. The crosswalk never rewrites historical v0 values.

[^67]: The subgroup caveat is recorded verbatim in the G4 v0.4 result document's "Retained caveats and limitations" and in the G5 v0.4 `retained_g4_v04_caveats` block. See also Endnote B on the arithmetic of normalized error and the narrow `Spearman_fidelity` IQR.

[^68]: G5 v0.6: `neural-geometry` PRs #32, #33, #34, #35, #36 and `systems-resonance` PRs #10, #11, #12, #13, #14; result review `docs/reviews/g5-v06-localization-result-review-2026-12-25.md`; package `g5-scientific-794b42f1-74ec-4ad8-8a91-abc6fe765f03` on the M5 Pro (manifest SHA-256 `0d8e4888…`, armed protocol `a9139e12…`, preflight receipt `0406b6eb…`, attempt receipt `c90fb5cd…`, run log `5b8f2ef7…`).

[^69]: Inkling-2-Mini: contract `protocols/measurement_contracts/neural_geometry_inkling2_mini_experiment_set_v1.json` (canonical `131a21bb…`), v2 protocol `protocols/measurement_contracts/neural_geometry_inkling2_mini_execution_protocol_v2.json` (canonical `2e7afd11…`, file `80daef41…`), result review `docs/reviews/inkling2-mini-g4-g5-v2-result-review-2026-12-26.md`, package `inkling2-experiment-041b3531-31e3-49d5-b4bc-2ce80da84916` on the M1 Max. Package file SHA-256: `inkling2_plan.json` `8fa4fe43…`, `inkling2_group_metric_vectors.jsonl` `f9407421…`, `inkling2_g4_result.json` `eb4ef1b0…`, `inkling2_g5_result.json` `6a3e4c03…`, `inkling2_summary.json` `832f1d76…`, `inkling2_manifest.json` `7d72b60e…`; attempt receipt `25ab79fb…`; run log `0449b1eb…`.

[^70]: Host-sensitivity check run on 2026-12-26 on the M5 Max against the byte-identical copy of the v2 package at `$NG_LAB_ROOT/reports/2026-12-26-inkling2-mini-g4-g5-v2/package` (the six package files match the manifest SHA-256 values). The replay on the M1 Max host where the run executed was rechecked and returned `valid: true` with exit 0.

[^71]: `systems-resonance` `docs/research/double-integrator-measurement-semantics-v0.1.md` (commit `v0.1.0-mitnc`). The protocol hash, outcome, and disposition are recorded there; the held-out surface is disjoint from both prior surfaces and contains 24 viable and 24 unsafe states. The R1.3 event record and its interpretation change are described in the same document.

[^72]: The G4 v0.3 invalidation numbers are recorded in the G4 v0.4 claim ledger entry and `docs/research/claim-ledger.md` in `systems-resonance` commit `v0.1.0-mitnc`. G4 v0.3's primary evaluation has been superseded by `v0.1.0-mitnc fix(remediation): invalidate G4 v0.3, halt G5, add G4 v0.4 rank/leakage firewall and AST preflight`.

[^73]: `reliability-instrumentation` `README.md` (commit `tier2-private-ref`): "The complete synthetic control passes, but the current v0.14 kit is `not_ready` because the upstream normative profile is absent." The preflight module is `src/reliability_instrumentation/specification_transmissibility.py`.

[^74]: Wurgaft et al., "Manifold Steering," arXiv:2605.05115; Engels et al., "Not All Language Model Features Are One-Dimensionally Linear," arXiv:2405.14860; Feucht et al., "Arithmetic in the Wild," arXiv:2605.01148; Goodfire, "The World Inside Neural Networks."
[^75]: Inkling-2-Mini neuron/head capture v3: `neural-geometry` protocol `protocols/measurement_contracts/neural_geometry_inkling2_module_tap_capture_protocol_v3.json` (canonical `29a639ba504ec6b9f6f907a30695df2c8983a2578ddd88be88a829c24ea10bb9`, file `004f386eb2b6db1ffa27f1c4b5a4f5a4ed0151d9a0257f5d6564a4daa51f6bb4`), runtime `src/neural_geometry/inkling2_module_tap_runtime_v3.py`, capture `src/neural_geometry/inkling2_module_tap_capture_v3.py`, commit `v0.1.0-mitnc`, review `docs/reviews/inkling2-neuron-head-tap-capture-v3-result-review-2026-12-28.md`. Package `inkling2-module-tap-capture-21f3d493-1bb7-4f99-9640-10892fe66053`.
[^76]: Full-model capture v2 and Inkling Model Atlas: `docs/plans/inkling2-model-atlas-2026-12-27.md`; package `inkling2-model-atlas-capture-e8696a3d-bd6a-4b30-bed4-8b079ad5c998`; review `docs/reviews/inkling2-model-atlas-capture-v2-result-review-2026-12-27.md`; Atlas read models v1–v4 in `src/neural_geometry/neural_atlas_inkling2_model_atlas*.py`.
[^77]: Module-tap v1/v2: `docs/reviews/inkling2-module-tap-capture-result-review-2026-12-27.md` and `docs/reviews/inkling2-module-tap-routing-capture-v2-result-review-2026-12-27.md`; protocols `..._module_tap_capture_protocol_v1.json` / `..._v2.json`; `inkling2_module_tap_diagnostics*.py`. Both one-shots are consumed.
[^78]: M4 OFS scientific bundle: `invariantcomputer/fixtures/neural-atlas-bundle.m4-neuron-head.v1.json` (569,338 bytes, SHA-256 `e524a1df110e020215998bf201c687301bcb54362857488e826fec12ff5ac3d7`, canonical manifest `c5d0f5ce5d56a4677f5012fdf0a57f45a034b7f99869b69399194998963e7a01`), with proto field 20 added in `invariantcomputer` commit `tier2-private-ref`; Go validator `runtime/internal/scientificbundle/import.go`; Swift validator `apps/macos/Packages/ICWorkspace/Sources/ICWorkspace/RuntimeSessionModels.swift`.
[^79]: InvariantOS Neural Atlas prototype: `worldset-os/docs/invariantos-ui/prototype/index.html` and `prototype/neural-atlas-bundle.v1.json`, commits `tier2-private-ref` and `tier2-private-ref` (specimen picker with the M4 bundle spine, Model Atlas v4 and v3 folio spines, the neuron/head capture v3 view, and the synthetic 3-tap probe); verifier `docs/invariantos-ui/verification/verify_neural_atlas_mode.mjs` reports `NEURAL ATLAS OK` with manifest `c5d0f5ce5d56…7a01 (MATCH)` and `2280/2304` attention-row heads measured.
[^80]: Per-token v4 and OFS streaming plan: `docs/plans/inkling2-per-token-v4-and-ofs-streaming-plan-2026-12-28.md` (status `IMPLEMENTED_SOFTWARE_ONLY_NOT_EXECUTED_NOT_AUTHORIZED`); gate reassessment: `docs/reviews/inkling2-scientific-gate-and-method-alignment-reassessment-2026-12-28.md`. Both are engineering/audit documents only; no v4 execution is authorized.
[^81]: `structural-observability` research monograph `manuscript.md`: "The trained MFKAN benchmark narrowed the claim further. Concatenation achieved test and sealed NRMSE of 0.0842 and 0.3254, compared with 0.1029 and 0.4524 for PHF. ... The G2 promotion gate remained closed." `G2Status=NOT_PROMOTED`.
[^82]: `structural-observability-experiments/papers/perceptual-shadows/v4/README.md`: "the corrected 64-trial suite has only one strict-gate pass. After the telemetry RNG repair, that pass identifies a narrow reverse-causal, PCA, `alpha=0.25` lead, but the broader blended topology+telemetry claim remains blocked by negative average lift against time-permuted telemetry and the best single-channel baseline."
[^83]: `ofs-runtime/runtime/src/ofs_runtime/scientific_bundle_attestation.py` supports `OFS_BUNDLE_DIGEST_V1`, `OFS_BUNDLE_DIGEST_V1_M2`, `OFS_BUNDLE_DIGEST_V1_M3_FOLIO`, and `OFS_BUNDLE_DIGEST_V1_M4_NEURON_HEAD`; it validates the `folioSpine` and `neuronHeadCapture` sections fail-closed, and its `RECORD_TYPE_CEILINGS` allows `NeuralFolioCartographyReceiptV1` and `NeuronHeadCaptureReceiptV1` at E1 (commit `proprietary-ref`). `cd ofs-runtime/runtime && uv run pytest tests/test_scientific_bundle_attestation.py -q` observes `64 passed, 1 failed` (`test_adapter_package_requirement_and_core_identity_are_not_poisoned`, pre-existing environment failure; baseline was `62 passed, 1 failed`).
[^84]: `ofs-runtime` commit `proprietary-ref`; `observer-frame-system` commit `proprietary-ref`. `ofs-runtime/runtime/src/ofs_runtime/scientific_bundle_attestation.py` adds `DIGEST_PROFILE_V1_M3_FOLIO` and `DIGEST_PROFILE_V1_M4_NEURON_HEAD`, validates `folioSpine` and `neuronHeadCapture` fail-closed, and adds `NeuralFolioCartographyReceiptV1` and `NeuronHeadCaptureReceiptV1` to `RECORD_TYPE_CEILINGS` at E1. `observer-frame-system/src/observer_frame_system/adapters/neural_geometry.py` adds the same two receipt types to `NEURAL_GEOMETRY_CLAIM_RUNG_CEILINGS` at E1. `cd ofs-runtime/runtime && uv run pytest tests/test_scientific_bundle_attestation.py -q` → `64 passed, 1 failed` (pre-existing `test_adapter_package_requirement_and_core_identity_are_not_poisoned`); `uv run pytest tests/test_scientific_adapters_v1.py -q` → `48 passed`.

---

## Endnotes

**Endnote A. On the word "observability."** This paper uses *structural neural observability* (SNO) for a frame-relative property of interpretability instruments. It is not the linear-systems-theory notion of observability (whether the state of a dynamical system is determined by its outputs), nor the statistical notion of an observed variable. The relation is conceptual: control theory asks when an output map loses the state; embedology asks when a coordinate map preserves dynamics up to diffeomorphism; SNO asks, empirically, whether a declared interpretability frame preserves enough intrinsic metric, topology, density, and neighborhood structure for the conclusions drawn from it. The program's own tuple and the definition are in `docs/formal-framework.md` (`neural-geometry` commit sanitized public snapshot).

**Endnote B. The arithmetic of normalized RMSE and the structured-subgroup caveat.** The G4 target vector is standardized per target metric using train-only median and IQR, then predicted with a ridge family selected on calibration only. The raw per-metric RMSEs on the primary split are small (`PSE_v1` `0.0567`, `Spearman_fidelity` `0.1275`, `LGD_v1` `0.2171`, `neighbor_edge_recall` `0.1514`), but the training IQR of `Spearman_fidelity` is only `0.1764`, so a raw error of that magnitude becomes a large normalized error. The structured-subgroup aggregate (`0.604975`) is therefore not a contradiction of the aggregate pass (`0.419148`): it averages the three structured primary groups `clock_hours_v0` (`0.373061`, within tolerance), `mod10_residues_v0` (`0.639644`), and `months_offset_addition_multitemplate_answered_v0` (`0.802221`), while the three shuffled-label controls average `0.233322` (`0.182894`, `0.425820`, `0.091250`, all within tolerance). Every downstream contract is required to report this subgroup separately rather than fold it into the macro value. The Inkling nominal result shows the same pattern on the same roster: structured subgroup `0.524003` (`clock_hours_v0` `0.604078`, `mod10_residues_v0` `0.369318`, `months_offset_addition_multitemplate_answered_v0` `0.598612`) versus control subgroup `0.260966` (`clock_hours_shuffled_labels_v0` `0.143668`, `mod10_residues_shuffled_labels_v0` `0.367188`, `months_offset_addition_multitemplate_answered_shuffled_labels_v0` `0.272042`).

**Endnote C. What SHA-256 content binding establishes, and what it does not.** The G4 v0.4 receipt states that "integrity is SHA-256 content binding, not a cryptographic signature." A SHA-256 digest binds the bytes of a receipt to the bytes of the artifacts it lists; it detects altered content and enables exact replay, but it does not prove who produced the artifact. The program's protection against misattribution comes from Git commit history, the stack pin ledger, and the one-shot execution records, not from the hash alone.

**Endnote D. The evidence-stage ladder is an order, not a magnitude.** E1 is not a weak E2: it is a different kind of statement. E1 says that the software does what its contract says on its declared inputs; E2 says that under a frozen protocol, the measured behavior of a bounded system matched the preregistered rule. A passing E1 contract can never be promoted to E2 by repeating it, and an E2 result in one repository is never inherited by another repository's adapters. The ladder is a claim-control device, not a statistical confidence scale. Adding a second model under the same roster is still an E2 statement: it is not E3 external validity and not E4 independent replication.

**Endnote E. Naming collisions.** Three names need qualification whenever they appear. (1) `SO_v1` is the four-factor SNO score of §4.3; the SOA v1 record family (`RankingRecord`, `CalibrationRecord`, `ShadowRecord` v1.0) is a separate system with its own schemas and its own "SO" abbreviation. (2) `LGD_v1` (Local Geodesic Distortion) and `LGDisc_v1` (Local Guidance Discordance) are distinct observables and must not share an acronym. (3) The legacy v0 field historically called `LGDisc` is labelled `LGD_bounded_proxy` in the compatibility crosswalk (§4.5).

**Endnote F. Corpus supersession and owner-deferred remediation.** The 2026-12-25 corpus register records each prior document's status: the v1.3-alpha scientific draft and monograph mirror receive dated evidence-status banners and are preserved; the second-draft assembly is superseded and points to the individual drafts; the System Resonance Draft 2.0's G4 v0.3 numbers are invalid and its G5 description is superseded; Reliability Science Instrumentation Drafts 0.1/0.4 need a Draft 0.5 alignment; the Neural Stratum manuscript is hash-bound and untouched; the structural-observability theory archive contains E0 essays and outdated terminology; and Knowledge as Replicable Geometry Draft 2.3 uses local `PS`/`SO`/`LGD` names that are not formal-v1. All of these are preserved, not rewritten, and the owner-deferred remediation list is in `writing/corpus-review-and-update-register-2026-12-25.md`.

**Endnote G. On the two-model evidence.** The Inkling-2-Mini experiment is a second exact-roster E2 instance: each model has its own fitted 4-to-4 affine-ridge map and its own normalizer, both are evaluated on the same 26 opened G4 v0.4 prompt groups (14 training, 6 calibration, 6 primary), and the four sealed `letters` replication groups remain unopened. The Pythia map is not applied to Inkling states, so the result is evidence that the Inkling four-observable observer line is not specific to one model architecture, not evidence of cross-model transfer.

---

## References

Amari, Shun-ichi, and Hiroshi Nagaoka. *Methods of Information Geometry*. Translations of Mathematical Monographs 191. Providence, RI: American Mathematical Society, 2000.

Bhattacharyya, A. "On a Measure of Divergence Between Two Statistical Populations Defined by Their Probability Distributions." *Bulletin of the Calcutta Mathematical Society* 35 (1943): 99–109.

Biderman, Stella, Hailey Schoelkopf, Quentin Gregory Anthony, et al. "Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling." arXiv:2304.01373, 2023. https://arxiv.org/abs/2304.01373.

Carlsson, Gunnar. "Topology and Data." *Bulletin of the American Mathematical Society* 46, no. 2 (2009): 255–308. https://doi.org/10.1090/S0273-0979-09-01249-x.

Chung, SueYeon, and L. F. Abbott. "Neural Population Geometry: An Approach for Understanding Biological and Artificial Neural Networks." *Current Opinion in Neurobiology* 70 (2021): 137–144. https://doi.org/10.1016/j.conb.2021.10.010.

Coifman, Ronald R., and Stéphane Lafon. "Diffusion Maps." *Applied and Computational Harmonic Analysis* 21, no. 1 (2006): 5–30. https://doi.org/10.1016/j.acha.2006.04.006.

Cunningham, Hoagy, Aidan Ewart, Logan Riggs, Robert Huben, and Lee Sharkey. "Sparse Autoencoders Find Highly Interpretable Features in Language Models." In *International Conference on Learning Representations (ICLR)*, 2024. arXiv:2309.08600. https://arxiv.org/abs/2309.08600.

Da Silva, Patrick Queiroz, Hari Sethuraman, Dheeraj Rajagopal, Hannaneh Hajishirzi, and Sachin Kumar. "Steering off Course: Reliability Challenges in Steering Language Models." In *Proceedings of the 63rd Annual Meeting of the Association for Computational Linguistics*, 19856–19882. 2025. https://aclanthology.org/2025.acl-long.974/.

Dathathri, Sumanth, et al. "Plug and Play Language Models: A Simple Approach to Controlled Text Generation." In *International Conference on Learning Representations (ICLR)*, 2020. https://openreview.net/forum?id=H1edEyBKDS.

Edelsbrunner, Herbert, David Letscher, and Afra Zomorodian. "Topological Persistence and Simplification." *Discrete & Computational Geometry* 28 (2002): 511–533. https://doi.org/10.1007/s00454-002-2885-x.

Elhage, Nelson, et al. "Toy Models of Superposition." Transformer Circuits Thread, Anthropic, 2022. https://transformer-circuits.pub/2022/toy_model/index.html.

Engels, J., E. J. Michaud, I. Liao, W. Gurnee, and M. Tegmark. "Not All Language Model Features Are One-Dimensionally Linear." arXiv:2405.14860, 2024 (ICLR 2025). https://arxiv.org/abs/2405.14860.

Feucht, Fabian, et al. "Arithmetic in the Wild: Llama Uses Base-10 Addition to Reason About Cyclic Concepts." arXiv:2605.01148, 2026. https://arxiv.org/abs/2605.01148.

Geifman, Yonatan, and Ran El-Yaniv. "Selective Classification for Deep Neural Networks." In *Advances in Neural Information Processing Systems* 30, 4878–4887. 2017.

Geiger, Atticus, Hanson Lu, Thomas Icard, and Christopher Potts. "Causal Abstractions of Neural Networks." In *Advances in Neural Information Processing Systems* 34. 2021. arXiv:2106.02997. https://arxiv.org/abs/2106.02997.

Goodfire. "A Geometric Calculator Inside a Neural Network." 2026. https://www.goodfire.ai/research/a-geometric-calculator.

Goodfire. "Steering Along Manifolds to Control Neural Networks." 2026. https://www.goodfire.ai/research/manifold-steering.

Goodfire. "The World Inside Neural Networks." 2026. https://www.goodfire.ai/research/the-world-inside-neural-networks.

Guo, Chuan, Geoff Pleiss, Yu Sun, and Kilian Q. Weinberger. "On Calibration of Modern Neural Networks." In *Proceedings of the 34th International Conference on Machine Learning*, PMLR 70:1321–1330. 2017.

Invariant Dynamics Holdings LLC. *distributed-knowledge-mesh*. GitHub repository. https://github.com/InvariantDynamics/distributed-knowledge-mesh. Commit `tier2-private-ref`.

Invariant Dynamics Holdings LLC. *invariantcomputer*. GitHub repository. https://github.com/InvariantDynamics/invariantcomputer. Commits `tier2-private-ref`, `tier2-private-ref`, `tier2-private-ref`, and `tier2-private-ref`.

Invariant Dynamics Holdings LLC. *worldset-os*. GitHub repository. https://github.com/InvariantDynamics/worldset-os. Commits `tier2-private-ref` and `tier2-private-ref`.

Invariant Dynamics Holdings LLC. *neural-geometry*. GitHub repository. https://github.com/InvariantDynamics/neural-geometry-mitnc. Commits sanitized public snapshot, `v0.1.0-mitnc`, `v0.1.0-mitnc`, `v0.1.0-mitnc`, and `v0.1.0-mitnc`.

Invariant Dynamics Holdings LLC. *neural-stratum*. GitHub repository. https://github.com/InvariantDynamics/neural-stratum. Commits `tier2-private-ref` and `tier2-private-ref`.

Invariant Dynamics Holdings LLC. *observer-frame-system*. GitHub repository. https://github.com/InvariantDynamics/observer-frame-system. Commits `proprietary-ref` and `proprietary-ref`.

Invariant Dynamics Holdings LLC. *orion-cartography-suite*. GitHub repository. https://github.com/InvariantDynamics/orion-cartography-suite. Commit `tier2-private-ref`.

Invariant Dynamics Holdings LLC. *reliability-instrumentation*. GitHub repository. https://github.com/InvariantDynamics/reliability-instrumentation. Commit `tier2-private-ref`.

Invariant Dynamics Holdings LLC. *structural-observability-algorithms*. GitHub repository. https://github.com/InvariantDynamics/structural-observability-mitnc-algorithms-mitnc. Commit `v0.1.0-mitnc`.

Invariant Dynamics Holdings LLC. *systems-resonance*. GitHub repository. https://github.com/InvariantDynamics/systems-resonance-mitnc. Commits `v0.1.0-mitnc` and `v0.1.0-mitnc`.

Kim, Been, Martin Wattenberg, Justin Gilmer, Carrie Cai, James Wexler, Fernanda Viégas, and Rory Sayres. "Interpretability Beyond Feature Attribution: Quantitative Testing with Concept Activation Vectors (TCAV)." In *Proceedings of the 35th International Conference on Machine Learning*, PMLR 80:2668–2677. 2018. https://proceedings.mlr.press/v80/kim18d.html.

Kornblith, Simon, Mohammad Norouzi, Honglak Lee, and Geoffrey Hinton. "Similarity of Neural Network Representations Revisited." In *Proceedings of the 36th International Conference on Machine Learning*, PMLR 97:3519–3529. 2019.

Kriegeskorte, Nikolaus, Marieke Mur, and Peter Bandettini. "Representational Similarity Analysis – Connecting the Branches of Systems Neuroscience." *Frontiers in Systems Neuroscience* 2 (2008): 4. https://doi.org/10.3389/neuro.06.004.2008.

Kullback, S., and R. A. Leibler. "On Information and Sufficiency." *Annals of Mathematical Statistics* 22, no. 1 (1951): 79–86. https://doi.org/10.1214/aoms/1177729694.

McInnes, Leland, John Healy, and James Melville. "UMAP: Uniform Manifold Approximation and Projection for Dimension Reduction." arXiv:1802.03426, 2018. https://arxiv.org/abs/1802.03426.

MLX. *An array framework for Apple silicon*. ml-explore, 2023. https://github.com/ml-explore/mlx.

Olshausen, Bruno A., and David J. Field. "Emergence of Simple-Cell Receptive Field Properties by Learning a Sparse Code for Natural Images." *Nature* 381 (1996): 607–609. https://doi.org/10.1038/381607a0.

Park, Kiho, Yo Joong Choe, and Victor Veitch. "The Linear Representation Hypothesis and the Geometry of Large Language Models." arXiv:2311.03658, 2023. https://arxiv.org/abs/2311.03658.

Platt, John. "Probabilistic Outputs for Support Vector Machines and Comparisons to Regularized Likelihood Methods." In *Advances in Large Margin Classifiers*, edited by Alexander J. Smola, Peter Bartlett, Bernhard Schölkopf, and Dale Schuurmans, 61–74. Cambridge, MA: MIT Press, 1999.

Sauer, Tim, James A. Yorke, and Martin Casdagli. "Embedology." *Journal of Statistical Physics* 65 (1991): 579–616. https://doi.org/10.1007/BF01053745.

Singh, Gurjeet, Facundo Mémoli, and Gunnar Carlsson. "Topological Methods for the Analysis of High Dimensional Data Sets and 3D Object Recognition." In *Eurographics Symposium on Point-Based Graphics*, 91–100. 2007. https://doi.org/10.2312/SPBG/SPBG07/091-100.

Subramani, Archit, Nivedita Suresh, and Matthew E. Peters. "Extracting Latent Steering Vectors from Pretrained Language Models." In *Findings of the Association for Computational Linguistics: ACL 2022*, 669–679. 2022. https://arxiv.org/abs/2205.05124.

Takens, Floris. "Detecting Strange Attractors in Turbulence." In *Dynamical Systems and Turbulence, Warwick 1980*, Lecture Notes in Mathematics 898, 366–381. Berlin: Springer, 1981. https://doi.org/10.1007/BFb0091924.

Tenenbaum, Joshua B., Vin de Silva, and John C. Langford. "A Global Geometric Framework for Nonlinear Dimensionality Reduction." *Science* 290, no. 5500 (2000): 2319–2323. https://doi.org/10.1126/science.290.5500.2319.

Thinking Machines Lab. *Inkling-2-Mini*. Hugging Face model repository, 2026. https://huggingface.co/thinkingmachines/Inkling-2-Mini.

Turner, Alexander Matt, Lisa Thiergart, Gavin Leech, David Udell, and Monte MacDiarmid. "Activation Addition: Steering Language Models Without Optimization." arXiv:2308.10248, 2023. https://arxiv.org/abs/2308.10248.

Wurgaft, Daniel, Can Rager, Matthew Kowal, et al. "Manifold Steering Reveals the Shared Geometry of Neural Network Representation and Behavior." arXiv:2605.05115, 2026. https://arxiv.org/abs/2605.05115.

Zaher, Eslam, Maciej Trzaskowski, Quan Nguyen, and Fred Roosta. "The Geometric Wall: Manifold Structure Predicts Layerwise Sparse Autoencoder Scaling Laws." arXiv:2605.09887, 2026. https://arxiv.org/abs/2605.09887.

Zomorodian, Afra, and Gunnar Carlsson. "Computing Persistent Homology." *Discrete & Computational Geometry* 33 (2005): 249–274. https://doi.org/10.1007/s00454-004-1146-y.

Zou, Andy, Long Phang, Jason Wang, et al. "Representation Engineering: A Top-Down Approach to AI Transparency." arXiv:2310.01405, 2023. https://arxiv.org/abs/2310.01405.

---

## Appendix A: Exact commands and observed results

Commands in the first block were run on December 25, 2026; the 2026-12-26 successor block at the end of this appendix was run on December 26, 2026 in `.worktrees/g5-v06/neural-geometry` (`v0.1.0-mitnc`; tree identical to `v0.1.0-mitnc`) with the sibling `systems-resonance` checkout at `v0.1.0-mitnc` (tree identical to `v0.1.0-mitnc`). Working directories are the checkouts named above: the `neural-geometry` worktree at `.worktrees/roadmap-20261224/neural-geometry` on `main` sanitized public snapshot; the `systems-resonance` main checkout at `v0.1.0-mitnc`; the `neural-stratum` main checkout at `tier2-private-ref`; the `invariantcomputer` origin/main worktree at `invariantcomputer/.worktrees/roadmap-20261224/invariantcomputer` at `tier2-private-ref`; the `reliability-instrumentation` worktree at `.worktrees/roadmap-20261224/reliability-instrumentation` on `main` `tier2-private-ref`; the `observer-frame-system` worktree at `.worktrees/roadmap-20261224/observer-frame-system` at `proprietary-ref`; and the `structural-observability-algorithms` worktree at `.worktrees/roadmap-20261224/structural-observability-algorithms` at `v0.1.0-mitnc`.

```sh
# --- neural-geometry (sanitized public snapshot) ---
uv run pytest -q
# -> 1583 passed in 198.58s (0:03:18)

uv run python scripts/validate_stage.py no-model
# -> exit 0 (docs local-link, secret-marker, placeholder-marker scans clean)

uv run ng-validate-formal-sno-metrics \
  --protocol protocols/metric_contracts/sno_formal_metrics_v1.json \
  --report tests/fixtures/formal_metrics/valid_reference_v1.json
# -> {"claim_classification": "formal_metric_validation_not_sno_validity", "errors": [],
#     "evidence_class": "FORMAL_METRIC_IMPLEMENTATION_VALIDATION",
#     "metric_ids": ["LGD_v1", "LGDisc_v1", "PSE_v1", "PS_v1", "SO_v1"],
#     "protocol_valid": true, "schema_version": "sno.formal_metrics_validation.v1",
#     "scientific_claim_ready": false, "valid": true}

uv run pytest tests/test_formal_metrics.py -q
# -> 35 passed

uv run ng-geometry-diagnostics-report --output /tmp/ng-geometry-diagnostics/report.json
uv run ng-validate-geometry-diagnostics-report --report /tmp/ng-geometry-diagnostics/report.json
# -> {"errors": [], "gate_count": 7, "passed": true,
#     "schema_version": "sno.geometry_diagnostics_report_validation.v0", "valid": true}

uv run pytest tests/test_geometry_diagnostics_report.py tests/test_tomographic_mfkan_ng2d_decision.py -q
# -> 11 passed

uv run ng-validate-tomographic-mfkan-ng2d-decision --repo-root .
# -> {"contract_id": "tomographic_mfkan_ng2d_decision_v0", "docs_verified": true,
#     "execution_authorized": false, "frozen_variant_count": 7,
#     "gate_id": "tomographic_mfkan_escalation_gate_v0",
#     "lab_evidence_bound": ["baseline_observer", "ng2_comparison_report",
#       "sparsity_comparison_report", "surrogate_dataset", "training_contract"],
#     "schema_version": "sno.tomographic_mfkan_ng2d_decision_validation.v0", "valid": true}

# --- systems-resonance (v0.1.0-mitnc) ---
uv run pytest -q
# -> 223 passed, 8 subtests passed in 165.99s (0:02:45)

uv run system-resonance-validate-neural-g5-v04 --repo-root .
# -> valid: true; execution_authorized: false; g4_v04_receipt_verified: true;
#    measurement_cell_count: 9; observation_count: 234; opened_group_count: 26;
#    status: valid_but_blocked_pending_one_shot_authorization;
#    structured_primary_subgroup_caveat_nrmse: 0.6049751719986644

uv run system-resonance-validate-neural-g5-v04-execution --repo-root .
# -> valid: true; execution_authorized: false; status:
#    valid_but_blocked_pending_producer_reconciliation_and_owner_one_shot_authorization;
#    reconciliation_item_ids: ["authorization-arming", "design-protocol-identity",
#      "record-roster-v04", "retired-readiness-predecessor"];
#    sealed_replication_group_count: 4; required_check_id_count: 16;
#    producer_commit: v0.1.0-mitnc

# --- neural-stratum (tier2-private-ref) ---
make check
# -> 1106 passed in 133.38s; PASS ... NO_AUTHORITY

# --- invariantcomputer (origin/main tier2-private-ref; worktree invariantcomputer/.worktrees/roadmap-20261224/invariantcomputer) ---
cd runtime && go test ./...
# -> 19 packages: 15 ok, 4 no test files
cd .. && make session-integration
# -> Test "The supervisor opens a real workspace session and restores one killed runtime" passed

# --- reliability-instrumentation (tier2-private-ref) ---
uv run pytest -q
# -> 242 passed in 16.01s

uv run ruff check src tests
# -> All checks passed!

# --- observer-frame-system (proprietary-ref) ---
uv run --locked pytest -q
# -> 820 passed in 34.09s
uv run --locked python scripts/validate_adapter_removal.py
# -> 767 passed; OFS P4 adapter-removal validation: PASS
make validate
# -> validate PASS (E1 software conformance ceiling)

# --- structural-observability-algorithms (v0.1.0-mitnc) ---
uv run --offline pytest tests/test_v1_partial_observability.py tests/test_v1_support_credit.py -q
# -> 7 passed
```

### 2026-12-26 successor validation block

```sh
# --- neural-geometry (origin/main v0.1.0-mitnc; final main after PR #40) ---
uv run pytest -q
# -> 1650 passed, 15 skipped in 201.69s (0:03:21)
#    (15 skipped: cross-repo parity tests with sibling checkouts absent under .worktrees/g5-v06: orion-cartography-suite, distributed-knowledge-mesh, neural-stratum)

uv run python scripts/validate_stage.py no-model
# -> exit 0 (1650 passed, 15 skipped in 203.77s (0:03:23); docs link/secret/placeholder scans clean)

uv run pytest tests/test_inkling2_observer.py tests/test_inkling2_experiment_contract.py tests/test_inkling2_experiment_runner.py tests/test_inkling2_experiment_analysis.py tests/test_inkling2_result_review.py tests/test_inkling2_v2_result_review.py -q
# -> 21 passed

uv run python -m neural_geometry.inkling2_experiment_contract \
  --contract protocols/measurement_contracts/neural_geometry_inkling2_mini_experiment_set_v1.json
# -> {"canonical_sha256": "131a21bb7fc66c5825fbeb42f27d24bdc7f581f9673f5a1d334c153c3bcf6f27",
#     "contract_id": "neural_geometry_inkling2_mini_experiment_set_v1", "execution_authorized": false,
#     "formal_v1_metric_names": ["PSE_v1", "Spearman_fidelity", "LGD_v1", "neighbor_edge_recall"],
#     "measurement_cell_count": 9, "model_id": "Inkling-2-Mini-oQ4e-mtp", "opened_group_count": 26,
#     "schema_version": "sno.neural_geometry_inkling2_mini_experiment_set_validation.v1",
#     "sealed_replication_group_count": 4, "valid": true, "visit_count": 48}

uv run ng-validate-project-governance --repo-root .
# -> valid: true; package_entry_point_count: 292; file_surface_count: 18

# --- systems-resonance (origin/main v0.1.0-mitnc) ---
uv run --locked --group dev pytest -q
# -> 244 passed, 1 skipped, 8 subtests passed

# --- M5 Pro: G5 v0.6 package replay (outside Git) ---
uv run ng-validate-system-resonance-g5-localization-package \
  --consumer-repo-root ../systems-resonance \
  --protocol .../execution.v0.6.json \
  --design-protocol .../preregistration.v0.6.json \
  --package-dir ~/Research/neural-geometry-lab/system-resonance/g5/2026-12-25-pythia410m-g5-v0.6/package
# -> valid: true; candidate_final_token_cell_count: 7; scientific_candidate_found: true

# --- M1 Max: Inkling v2 package replay (outside Git) ---
PYTHONPATH=src /opt/homebrew/Cellar/omlx/0.8.9/libexec/bin/python3.11 \
  -m neural_geometry.inkling2_experiment_runner \
  --repo-root . \
  --protocol protocols/measurement_contracts/neural_geometry_inkling2_mini_execution_protocol_v2.json \
  --validate-package ~/neural-geometry-lab/runs/2026-12-26-inkling2-mini-g4-g5-v2/package
# -> {"candidate_final_token_cell_count": 9, "cell_count": 9,
#     "classification_counts": {"candidate_fixed_map_neighbor": 9}, "g4_predictive_pass": true,
#     "g4_primary_macro_error": 0.39248446609602466, "group_count": 26,
#     "one_shot_run_id": "pythia410m-inkling2-mini-localization-20261226-v2",
#     "package_id": "inkling2-experiment-041b3531-31e3-49d5-b4bc-2ce80da84916",
#     "replication_opened": false, "schema_version": "sno.inkling2_experiment_package_validation.v1",
#     "scientific_candidate_found": true, "valid": true}  (exit 0)

# --- M5 Max: Inkling v2 package replay of the same six files (exact-digest comparison is host-numeric sensitive) ---
uv run python -m neural_geometry.inkling2_experiment_runner \
  --repo-root . \
  --protocol protocols/measurement_contracts/neural_geometry_inkling2_mini_execution_protocol_v2.json \
  --validate-package $NG_LAB_ROOT/reports/2026-12-26-inkling2-mini-g4-g5-v2/package
# -> ValueError: Inkling2 G4 deterministic replay disagrees (exit 1); max float differences 5.773e-15 (G4), 6.217e-15 (G5)
```

**Reproducibility checklist.**

| Item | Status |
|---|---|
| Code | Public repositories listed in Data and Code Availability; exact commits in Appendix B |
| Data | Synthetic generators deterministic and in-repo; `EleutherAI/pythia-410m-deduped` (public) and `Inkling-2-Mini-oQ4e-mtp` (local M1 Max cache); raw payloads outside Git under `NG_LAB_ROOT` |
| Hyperparameters and thresholds | Frozen in JSON protocols under `protocols/metric_contracts/` and `protocols/measurement_contracts/` |
| Seeds | Frozen in protocols (e.g., G4 split salt `systems-resonance-pythia410m-g4-v0.4`; permutation seed `73021`; Stage 2 seed namespaces) |
| Statistical tests | Permutation nulls ($B = 1000$), family-stratified cluster bootstrap (10,000 resamples) where declared, exact replay error |
| Compute | Pythia-410M on CPU `float32` (8-file snapshot, `1,824,952,788` bytes; G4 FLOP accounting in §9.7) and Inkling-2-Mini oQ4e MLX on Apple M1 Max 32 GiB (15-file checkpoint, `16,873,811,514` bytes, outside Git) |
| Ethics / broader impact | Included above |
| Limitations | §10 |

**2026-12-28 Inkling deep-observation, M4 bundle, and v4 software block.** Run on the M5 Max (`neural-geometry` at `v0.1.0-mitnc`, `ofs-runtime` at `proprietary-ref`, `observer-frame-system` at `proprietary-ref`, `invariantcomputer` at `tier2-private-ref`, and `worldset-os` at `tier2-private-ref`; the earlier capture v3 block ran at `neural-geometry` `v0.1.0-mitnc`):

- `uv run pytest -q` in `neural-geometry` → `1855 passed in 283.13s`
- `uv run python scripts/validate_stage.py no-model` → exit `0`
- `uv run ng-validate-project-governance --repo-root .` → `valid: true`, `310` registered package entry points, `0` undocumented commands
- `uv run ng-run-inkling2-module-tap-capture-v3 --validate-protocol` → `valid: true`, `execution_authorized: false`, `authorization_consumed: false`, `tap_visit_count_per_group: 385`
- M1 Max authorized one-shot → exit `0`, package `inkling2-module-tap-capture-21f3d493-1bb7-4f99-9640-10892fe66053`
- `--validate-package` on M1 Max and M5 Max → exit `0`, `valid: true`, `measured_vector_count: 285`, `attention_row_measured_head_observation_count: 2280`, `attention_row_abstained_head_observation_count: 24`
- `make proto-lint && make check-generated && make proto-breaking` in `invariantcomputer` → exit `0`
- `cd runtime && go test ./...` → all packages `ok` (including `TestRepositoryM4NeuronHeadScientificBundleFixtureAndTamperRejection`)
- `make swift-test` in `invariantcomputer` → `SWIFT_TEST_EXIT=0`
- `node verification/verify_neural_atlas_mode.mjs` in `worldset-os/docs/invariantos-ui` → `NEURAL ATLAS OK — stratum-stage0-ofs-l4-inkling2-folio-spine-neuron-head-v3-m4 · OFS_BUNDLE_DIGEST_V1_M4_NEURON_HEAD · 10 receipts · 8 routes · manifest c5d0f5ce5d56…7a01 (MATCH) · neuron/head capture 2280/2304 heads measured`
- `uv run pytest tests/test_inkling2_module_tap_runtime_v4.py tests/test_inkling2_ofs_event_stream.py tests/test_inkling2_module_tap_capture_v4.py -q` → `7 passed`, `7 passed`, `12 passed`
- `uv run ng-run-inkling2-module-tap-capture-v4 --validate-protocol` → `valid: true`, `execution_authorized: false`, `authorization_consumed: false`
- `cd ofs-runtime/runtime && uv run pytest tests/test_scientific_bundle_attestation.py -q` → `64 passed, 1 failed` (pre-existing `test_adapter_package_requirement_and_core_identity_are_not_poisoned`)
- `cd observer-frame-system && uv run pytest tests/test_scientific_adapters_v1.py -q` → `48 passed`
- `uv run ng-validate-project-governance --repo-root .` → `valid: true`, `311` registered package entry points, `0` undocumented commands

---

## Appendix B: Claim-to-artifact index

| Claim or result | Primary artifact | Commit / pin |
|---|---|---|
| Formal-v1 metric contract (`PSE_v1`, `PS_v1`, `SO_v1`, `LGD_v1`, `LGDisc_v1`) | `neural-geometry/protocols/metric_contracts/sno_formal_metrics_v1.json`; `neural-geometry/docs/formal-framework.md`; `neural-geometry/tests/fixtures/formal_metrics/valid_reference_v1.json` | sanitized public snapshot |
| Formal-v1 implementation and validation | `neural-geometry/src/neural_geometry/formal_metrics.py`; `neural-geometry/tests/test_formal_metrics.py` | sanitized public snapshot |
| Stage 2A–2G known-geometry protocols and reviews | `neural-geometry/protocols/measurement_contracts/`; `neural-geometry/docs/reviews/stage2g-*.md`; `neural-geometry/docs/plans/project-assessment-and-next-stage-validation-trajectory-2026-07-13.md` | sanitized public snapshot |
| G4 v0.4 receipt and replay records | `systems-resonance/artifacts/reference/neural-geometry-pythia410m-g4-primary.v0.4/receipt.json` (`receipt_sha256 743f2665…`); `group_records.jsonl` (`63befd1b…`) | `v0.1.0-mitnc` |
| G4 v0.4 result document | `systems-resonance/docs/research/neural-geometry-g4-primary-result-v0.4.md` | `v0.1.0-mitnc` |
| G5 v0.4 preregistration | `systems-resonance/protocols/neural-geometry-pythia410m-g5-fixed-map-localization-preregistration.v0.4.json`; `systems-resonance/docs/research/neural-geometry-g5-fixed-map-localization-preregistration-v0.4.md` | `v0.1.0-mitnc` (`v0.1.0-mitnc`) |
| G5 v0.4 consumer execution binding | `systems-resonance/protocols/neural-geometry-pythia410m-g5-fixed-map-localization-execution.v0.4.json`; `systems-resonance/docs/research/neural-geometry-g5-fixed-map-localization-execution-consumer-binding-v0.4.md` | `v0.1.0-mitnc` (`v0.1.0-mitnc`) |
| NG-2 MFKAN evaluation | `neural-geometry/docs/tomographic-mfkan-ng2-evaluation-20261224.md`; `neural-geometry/docs/tomographic-mfkan-sparsity-ablation-20261224.md` | sanitized public snapshot |
| NG-2d decision contract and disposition | `neural-geometry/protocols/measurement_contracts/tomographic_mfkan_ng2d_decision_v0.json`; `neural-geometry/src/neural_geometry/tomographic_mfkan_ng2d_decision.py`; outside-Git receipt `ddebf7d1…` | sanitized public snapshot |
| SOA v1 records, partial observability, support credit | `structural-observability-algorithms/src/structural_observability/v1/`; `docs/formal/structural_observability.tex` | `v0.1.0-mitnc` |
| SOA v1 4-way parity readout | `neural-geometry/docs/reports/ADE-STE-001-research-body-and-stack-status-report-2026-12-24.md` §5.3; `distributed-knowledge-mesh/benchmarks/orion_dkm_parity/artifacts/wave_s1_4way/` | sanitized public snapshot; `tier2-private-ref`; `tier2-private-ref` |
| Persistent homology and behavior manifold | `neural-geometry/src/neural_geometry/persistent_homology.py`; `neural-geometry/src/neural_geometry/behavior_manifold.py` | sanitized public snapshot |
| Geometry diagnostics report (M2-R4) | `neural-geometry/src/neural_geometry/geometry_diagnostics_report.py`; `neural-geometry/tests/test_geometry_diagnostics_report.py` | sanitized public snapshot |
| OFS reference-only adapters | `observer-frame-system` adapter surface | `proprietary-ref` |
| Neural Stratum bridge and chain exporter | `neural-stratum` `build_stratum_soa_ofs_bundle`; `src/neural_stratum_dev/neural_atlas_bundle_export.py` | `tier2-private-ref`; `tier2-private-ref` |
| InvariantComputer read-only bundle import | `invariantcomputer/runtime/internal/scientificbundle/import_chain_test.go`; `fixtures/neural-atlas-bundle.v1.json`; `docs/NEURAL_ATLAS_SCIENTIFIC_BUNDLE_IMPORT.md` | `tier2-private-ref` (`tier2-private-ref`) |
| Reliability-instrumentation SOA v1 adapter and ablation vocabulary | `reliability-instrumentation/src/reliability_instrumentation/mof_adapter_v1.py`; `structural_ablation.py`; `schemas/structural_ablation_report.v0.6.schema.json` | `tier2-private-ref` |
| Stack pin ledger | `neural-geometry/protocols/governance/stack_pin_ledger_v1.json`; `neural-geometry/src/neural_geometry/stack_pin_ledger.py` | sanitized public snapshot |
| Corpus review and prior-paper status | `neural-geometry/writing/corpus-review-and-update-register-2026-12-25.md` | sanitized public snapshot |
| Prior consolidated report (this paper's source) | `neural-geometry/writing/Structural_Neural_Observability_Comprehensive_Report_v1_0.md` | sanitized public snapshot |
| G5 v0.6 protocol and consumer binding | `neural-geometry/protocols/measurement_contracts/`; `systems-resonance/protocols/neural-geometry-pythia410m-g5-fixed-map-localization-preregistration.v0.6.json`; `systems-resonance/protocols/neural-geometry-pythia410m-g5-fixed-map-localization-execution.v0.6.json` | `v0.1.0-mitnc`; `v0.1.0-mitnc` |
| G5 v0.6 result and review | `neural-geometry/docs/reviews/g5-v06-localization-result-review-2026-12-25.md`; outside-Git package `g5-scientific-794b42f1-74ec-4ad8-8a91-abc6fe765f03` | `v0.1.0-mitnc`; M5 Pro lab |
| G5 v0.5 metric-basis diagnosis | `neural-geometry/docs/reviews/g5-v05-localization-result-review-2026-12-25.md`; lab report `$NG_LAB_ROOT/reports/2026-12-25-g5-v05-metric-basis-diagnosis/` | `v0.1.0-mitnc`; M5 Max lab |
| Inkling experiment-set contract and observer | `neural-geometry/protocols/measurement_contracts/neural_geometry_inkling2_mini_experiment_set_v1.json`; `neural-geometry/src/neural_geometry/inkling2_observer.py`; `neural-geometry/src/neural_geometry/inkling2_experiment_contract.py` | `v0.1.0-mitnc` |
| Inkling v2 protocol, runner, and result review | `neural-geometry/protocols/measurement_contracts/neural_geometry_inkling2_mini_execution_protocol_v2.json`; `neural-geometry/src/neural_geometry/inkling2_experiment_runner.py`; `neural-geometry/docs/reviews/inkling2-mini-g4-g5-v2-result-review-2026-12-26.md`; outside-Git package `inkling2-experiment-041b3531-31e3-49d5-b4bc-2ce80da84916` | `v0.1.0-mitnc`; M1 Max lab |
| Inkling v1 one-shot result review and correction | `neural-geometry/docs/reviews/inkling2-mini-g4-g5-result-review-2026-12-26.md`; corrected replay outside Git at `reports/2026-12-26-inkling2-mini-g4-g5-v1/corrected_analysis/` | `v0.1.0-mitnc`; `v0.1.0-mitnc` |
| This paper | `neural-geometry/writing/Structural_Neural_Observability_Academic_Paper_v4_0.md` | `v0.1.0-mitnc` + current commit |
| Inkling full-model capture v2 and Model Atlas | `neural-geometry/docs/plans/inkling2-model-atlas-2026-12-27.md`; `neural-geometry/src/neural_geometry/neural_atlas_inkling2_model_atlas_v4.py`; outside-Git package `inkling2-model-atlas-capture-e8696a3d-bd6a-4b30-bed4-8b079ad5c998` | `v0.1.0-mitnc`; M1 Max/M5 Max lab |
| Module-tap and MoE-routing v1/v2 | `neural-geometry/src/neural_geometry/inkling2_module_tap_runtime.py`, `..._v2.py`, `..._capture.py`, `..._capture_v2.py`; protocols `..._v1.json`, `..._v2.json` | `v0.1.0-mitnc`; M1 Max lab |
| Neuron/head capture v3 | `neural-geometry/src/neural_geometry/inkling2_module_tap_runtime_v3.py`; `..._capture_v3.py`; protocol `..._v3.json`; review `docs/reviews/inkling2-neuron-head-tap-capture-v3-result-review-2026-12-28.md`; outside-Git package `inkling2-module-tap-capture-21f3d493-1bb7-4f99-9640-10892fe66053` | `v0.1.0-mitnc`; M1 Max/M5 Max lab |
| Gate/method alignment reassessment | `neural-geometry/docs/reviews/inkling2-scientific-gate-and-method-alignment-reassessment-2026-12-28.md` | `v0.1.0-mitnc` + current commit |
| Per-token v4 / OFS streaming plan | `neural-geometry/docs/plans/inkling2-per-token-v4-and-ofs-streaming-plan-2026-12-28.md` | `v0.1.0-mitnc` + current commit |
| M4 OFS scientific bundle | `invariantcomputer/fixtures/neural-atlas-bundle.m4-neuron-head.v1.json`; `invariantcomputer/runtime/internal/scientificbundle/import.go`; `invariantcomputer/proto/invariant/v1/scientific_bundle.proto`; `invariantcomputer/apps/macos/Packages/ICWorkspace/Sources/ICWorkspace/RuntimeSessionModels.swift` | `tier2-private-ref` |
| InvariantOS Neural Atlas prototype | `worldset-os/docs/invariantos-ui/prototype/index.html`; `prototype/neural-atlas-bundle.v1.json`; `verification/verify_neural_atlas_mode.mjs` | `tier2-private-ref`; `tier2-private-ref` |
| Position-stratified capture v4 and OFS JetStream stream | `neural-geometry/protocols/measurement_contracts/neural_geometry_inkling2_module_tap_capture_protocol_v4.json`; `src/neural_geometry/inkling2_module_tap_runtime_v4.py`; `src/neural_geometry/inkling2_module_tap_capture_v4.py`; `src/neural_geometry/inkling2_ofs_event_stream.py` | `v0.1.0-mitnc` |
| OFS M3/M4 attestation and E1 receipt ceilings | `ofs-runtime/runtime/src/ofs_runtime/scientific_bundle_attestation.py`; `observer-frame-system/src/observer_frame_system/adapters/neural_geometry.py` | `proprietary-ref`; `proprietary-ref` |

---

*Notes are set as footnotes following Chicago notes–bibliography style, with extended endnotes in the Endnotes section. Every empirical statement in this paper is traceable to a file path, commit, command, or published source named in the notes or appendices.*