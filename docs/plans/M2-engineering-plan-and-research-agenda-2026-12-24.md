# ADE-STE-003 — Engineering Plan and Research Agenda to M2: Externally Validated Research Platform

| Field | Value |
| --- | --- |
| Document ID | `ADE-STE-003` |
| Title | Engineering Plan and Research Agenda to M2: Externally Validated Research Platform |
| Date | 2026-12-24 |
| Status | Proposed program plan; no execution, deployment, or external publication is authorized by this document |
| Companions | `ADE-STE-001` (status report), `ADE-STE-002` (M1 plan and prospectus) |
| Baseline | M0 on 2026-12-24; M1 target defined in `ADE-STE-002`; this plan covers M1 → M2 and the M2 exit audit |
| Authority | `NO_AUTHORITY` |

## 0. Executive summary

**M2 is the point where Structural Neural Observability is no longer only internally reproducible.** It is an **Externally Validated Research Platform**:

1. one core SNO claim is independently replicated at **E4** by a separate author or organization using a sealed replication kit;
2. the result generalizes across at least **two model families** and **one non-LLM domain** under separate preregistrations;
3. the G4/G5 scientific line is resolved rather than left “eligible but unexecuted”;
4. persistent homology and behavior-manifold alignment have been evaluated rather than remaining proxies or plans;
5. the stack is released through governed, versioned contracts, with one end-to-end OFS-sealed metadata-only evidence path into InvariantComputer / Neural Atlas and no action authority leakage;
6. the research body has a manuscript-grade report and an external collaborator can reproduce the evidence without private producer state.

The plan is organized as **five gate families**:

- **Research evidence:** E3 external/generalization result, E4 independent replication, G5 resolution, persistent homology/behavior alignment evaluation.
- **Cross-domain and scaling:** second model family, capacity ladder, `MC_Maze_Small` v0.2 and optionally FALCON M1.
- **Governed platform:** OFS Core release line, active `ofs-runtime` selection, SOA v1, KAN-JSON v1.1, Neural Stratum bridge, InvariantComputer read-only bundle path.
- **Product proof:** Neural Atlas / InvariantComputer evidence workspace from real validated receipts.
- **Governance and reproducibility:** one-command clean-checkout matrix, pin/digest drift control, hygiene scans, ADE-STE-004 final audit.

The recommended execution sequence is 6 phases over roughly 26–30 working weeks, with parallelism across research and platform tracks. Exact calendar duration is resource-dependent; gates are the unit of truth, not dates.

---

## 1. M2 definition, acceptance gates, and non-goals

### 1.1 M2 operational definition

M2 is reached when a reviewer outside the producer environment can:

1. take one frozen SNO/observer-frame claim and its replication kit;
2. run it without access to untracked producer state;
3. reproduce the decision and artifact digests;
4. see the claim at its exact evidence stage, with negative results and limitations preserved;
5. inspect the result through an OFS-sealed, metadata-only bundle in InvariantComputer / Neural Atlas under `VIEW_ONLY` and `NO_AUTHORITY`; and
6. see that the underlying stack is on governed release versions with all supported validation paths green.

### 1.2 M2 gates

| Gate ID | Requirement | Measurable acceptance evidence | Owner |
| --- | --- | --- | --- |
| **M2-R1** | Core SNO claim at **E4** by independent replication | External author/organization consumes replication kit without producer state; signed/receipted replication report with package hashes and exact verifier baseline | Research lead + external author |
| **M2-R2** | Cross-family + cross-domain generalization | One second model family and one non-LLM domain (`MC_Maze_Small` v0.2; FALCON M1 optional extension) reproduce the observer-frame measurement under separate preregistered protocols and controls | Research lead + neural-observatory lead |
| **M2-R3** | G4/G5 resolution | G5 is either executed once under an authorized, frozen v0.4 protocol with pass/fail preserved, or formally closed with a recorded decision; no unresolved “eligible but unexecuted” state | Systems Resonance owner |
| **M2-R4** | Core mathematical upgrades | Vietoris-Rips persistent homology (`beta_0`, `beta_1`) with stability tests; Hellinger/Fisher behavior distances + `rho_geo`; steering-degradation simulation evaluated or explicitly falsified | Neural Geometry lead |
| **M2-E1** | Governed stack releases | OFS Core release line, active `ofs-runtime` selection, SOA v1, KAN-JSON v1.1, Neural Stratum bridge, reliability/Orion propagation all pinned, SBOM/provenance checked, clean-checkout validation matrix green | Stack lead |
| **M2-E2** | Evidence workspace proof | Neural Stratum → OFS L3 → InvariantComputer bundle import passes digest/tamper tests; Neural Atlas / InvariantComputer renders real sealed bundle metadata with `VIEW_ONLY`, `Act: DISABLED`, and no raw payload | InvariantComputer lead |
| **M2-E3** | External contract stability | Versioned external-facing contracts, deprecation policy, and at least one external author consuming the replication kit | Contracts lead |
| **M2-G1** | Publication-grade record | Manuscript-grade report with exact observer frames, claims, non-claims, negative results, commands, artifact hashes, and reproducibility appendix | Research lead + governance lead |

### 1.3 Non-goals

M2 does **not** claim or deliver:

- a production steering, live control, or autonomous-action product;
- a certified medical, clinical, biological, safety, or regulatory device;
- general system resonance, cross-domain mechanism, or universal interpretability;
- commercial deployment, multi-tenant SaaS, or customer production readiness;
- any E3/E4 claim for a model or dataset before the corresponding preregistered package exists.

**M3** (Governed Operational Research Product) requires a separate product program and is outside this plan.

---

## 2. Current baseline and gap to M2

### 2.1 Current remote-main baseline

| Repository | `origin/main` | Current evidence / role |
| --- | --- | --- |
| `neural-geometry` | `83be785` | SNO metrics, tomographic B-spline MFKAN, sparse basis diagnostics, guarded G5 producer |
| `systems-resonance` | `fa7584d` | G4 v0.4 receipt, G5 v0.4 preregistration/preflight; G5 not executed |
| `structural-observability-algorithms` | `7970629` | SOA v1 records, shadow-aware diffusion, `compare_observer_frames_v1` |
| `observer-frame-system` | `aa2b5e7` | OFS Core tracked `0.1.0.dev12`; adapters for SOA v1, KAN-JSON v1.1, Stratum L3, Spectrography v0.1, NG/G4 v0.4 |
| `ofs-runtime` | `5e7c870` | Active OFS Core `0.1.0.dev15`; isolated `0.2.0a1` candidate digests recorded |
| `distributed-knowledge-mesh` | `faab0d7` | Edge KAN-JSON v1.1, stitcher-propagated fields, 4-way parity benchmark |
| `orion-cartography-suite` | `442be68` | SOA v1 Orion builder + analytical B-spline KAN/MFKAN wrapper |
| `neural-stratum` | `692c856` | SOA v1 shadow / Spectrography v0.1 / OFS L3 export bridge |
| `invariantcomputer` | `99d51ca` | SHA-256 verified read-only OFS scientific bundle import |
| `neural-observatory` | `origin/main` | B0.22 authorization workflow design; pilot closed, 10 human decisions required; no BCI result |
| `reliability-instrumentation` | `d935c9d` | Reliability contracts; SOA v1 MOF/Shadow adapter work remains open |

### 2.2 Current strongest results

- **G4 v0.4 exact-roster E2 pass** in `systems-resonance` (`9bd924e`, merged `076cbad`): primary macro normalized RMSE `0.419148 <= 0.50`; `4/6` primary groups within `0.50`; structured-subgroup macro RMSE `0.604975`; `B=1000` row and family-block permutation nulls both `p=0.000999`; direct replay error `0.0`.
- **G5 v0.4 preregistration/preflight** (`fa7584d`): valid but blocked, `execution_authorized=false`, 9 frozen cells × 26 opened groups, 4 sealed replication groups.
- **G5 producer surface** (`4b1f4c3` in `neural-geometry`): guarded `ng-run-system-resonance-g5-localization` and package validator; tested with fake runtime only.
- **SOA v1 4-way parity** (`66d59bc` in DKM): root MRR `0.8750` full vs legacy `0.2307`; partial root-censored+25% dropout `0.6264` vs `0.1080`; shadow-gated inversion saves `48.33%–75.00%` HF inversions with small magnitude-RMSE deltas.
- **NG-2 MFKAN** (`0896c3c`): Bernoulli objective improves LOMO to `0.950000` (cap variant `0.958333`), but every variant still fails the fail-closed gate against the explicit BCE MLP baseline (`0.975000` LOMO / `0.887500` LOFO). Decision remains `hold_mfkan_as_diagnostic_runner`.
- **Stack bridges:** Neural Stratum bridge (`692c856`), OFS adapters (`aa2b5e7`), InvariantComputer scientific bundle import (`99d51ca`).

### 2.3 M2 gap summary

| Gate | Current state | Largest blocker |
| --- | --- | --- |
| M2-R1 | No independent external replication yet | M1 replication kit does not exist yet |
| M2-R2 | G4 v0.4 is Pythia-410M exact-roster only; `neural-observatory` B0.22 pilot closed | Need second model family and an authorized MC_Maze v0.2 protocol |
| M2-R3 | G5 preregistration valid, producer exists, no consumer v0.4 execution protocol | `systems-resonance` execution protocol + preflight + explicit owner decision |
| M2-R4 | Threshold-graph topology proxies; behavior-alignment code exists at smoke level; no binary likelihood MFKAN gate pass | Persistent homology, Hellinger alignment, NG-2d decision |
| M2-E1 | Some pins drift (`observer-frame-system` pins NG `0896c3c` while NG main is `83be785`); S3 reliability not done | Stack pin ledger, release-line reconciliation, S3 propagation |
| M2-E2 | Upstream import exists; no end-to-end OFS-sealed bundle test from Stratum through InvariantComputer | Integration fixture and digest/tamper tests |
| M2-E3 | Internal contracts exist; no external author has consumed a Neural Geometry replication kit | Real external handoff |
| M2-G1 | Strong internal reports; no manuscript-grade M2 publication packet | Assemble exact claims, commands, hashes, and negative results |

---

## 3. Research agenda

The research agenda is organized around six bounded claims. Each claim has a preregistered protocol, explicit controls, a decision rule, and a claim ceiling.

### 3.1 Research question map

| ID | Question | Primary hypothesis | Required evidence to advance |
| --- | --- | --- | --- |
| **RQ-FRAME** | Do observer-frame fidelity metrics predict when structural/distinguishability results fail under partial observation or projection? | `PSE_v1` up / `PS_v1` down predicts failure; `SO_v1` tracks frame preservation | Frozen protocol, held-out external or cross-domain result, negative controls, replication |
| **RQ-SURROGATE** | Do sparse B-spline MFKAN surrogates provide calibrated, grouped out-of-sample value over simple/MLP baselines? | A Bernoulli likelihood MFKAN can beat the unchanged grouped gate or should be retired | NG-2d comparison under LOMO/LOFO/panel splits + explicit MLP baseline |
| **RQ-TOPOLOGY** | Do Vietoris-Rips persistent homology and behavior-manifold Hellinger geometry recover meaningful structure where threshold graphs do not? | Circle → `beta_1=1`, line/tree → `beta_1=0`; `rho_geo` aligns activation and behavior geometry | Known-geometry synthetic suite + real model or BCI evaluation |
| **RQ-SCALE** | Do structural signals survive model-scale changes beyond tiny Pythia models? | Capacity-jump signatures are not an artifact of one scale | ≥4 model scales with label-shuffle, prompt-permutation, random-projection controls |
| **RQ-BIO** | Do the same observer-frame measurements transfer to partially observed neural recordings? | `MC_Maze_Small` v0.2 shows structural signals under channel loss beyond simple baselines | Preregistered held-out protocol after B0.22 decisions; trial/time/channel controls |
| **RQ-REPLICATE** | Can an independent author reproduce one central conclusion from a sealed package? | Yes, with no untracked producer state | External author replication receipt at E4 |
| **RQ-G4/G5** | Does the bounded computational-reducibility pocket survive G5 fixed-map localization? | G5 v0.4 decision is interpretable only after consumer protocol and explicit authorization | G5 v0.4 execution outcome preserved or formal closure |
| **RQ-SPARSE** | Is a sparse local basis a useful diagnostic for narrowing possibility space without degrading prediction? | Sparse basis credit and firing cap are informative but do not prove model-neuron interpretability | Mechanism tests + retained negative results; no claim without unchanged gates |

### 3.2 RQ-FRAME and RQ-TOPOLOGY: external generalization protocol

**Goal:** produce the first **E3** SNO result outside the exact G4 roster.

**Protocol requirements:**

- Freeze the observer frame before data access: model/checkpoint family, layer/token policy, prompt distribution, metric, projection, kNN/geodesic parameters, positive/control tasks, and noise/dropout regimes.
- Use at least two disjoint model families (e.g., Pythia family plus Llama/Qwen via `llama.cpp` adapter) and one non-LLM domain (`MC_Maze_Small`).
- Preserve prompt-family and subject/session separation. Never reuse G3R/G4 consumed prompt sets as fresh evidence.
- Include mandatory negative controls:
  - shuffled anomaly labels (`shuffled_anomaly`);
  - time-permuted telemetry (`time_permuted`);
  - root/parent-censored or dropped-channel partial observation;
  - random projection preserving dimension / random features;
  - panel/role leakage baselines for surrogate evaluations.
- Report both continuous and discrete results: `PSE_v1`, `PS_v1`, `SO_v1`, `LGD_v1`, `LGDisc_v1`, `rho_geo`, `beta_0`, `beta_1`, root MRR, top-1/top-3, and confidence/abstention.

**Deliverables:**

1. `neural-geometry` persistent homology module + known-geometry fixtures + stability report;
2. `neural-geometry` Hellinger/Fisher behavior-manifold distance + `rho_geo` report;
3. cross-model capacity ladder report;
4. `neural-observatory` MC_Maze_Small v0.2 protocol + metadata-only report;
5. a frozen E3 evidence package with raw artifacts outside Git and hashes recorded.

**Stop rules:** if controls match positives, if frame fidelity is not predictive, or if data access is not authorized, stop and retain the negative. Do not tune post hoc.

### 3.3 RQ-SURROGATE: NG-2d MFKAN decision protocol

Current NG-2 state is `hold_mfkan_as_diagnostic_runner`. The next slice must decide, not massage:

1. Obtain Z3-scale grouped support (or a preregistered small-support calibration method).
2. Train under the explicit objective contract:
   - MSE baseline;
   - Bernoulli objective;
   - optional firing-rate cap (`0.5`, weight `5.0`) and hidden L1 (`0.01`);
   - `platt` and `nested_platt` / `nested_isotonic` calibration.
3. Compare against the explicit `TomographicMLPBaseline` and simple baselines on grouped LOMO, LOFO, and panel splits.
4. Keep the existing escalation gate exactly as is.
5. Outcome options:
   - **PASS:** MFKAN beats all required grouped baselines and MLP baseline; record as E1 diagnostic, still not model evidence;
   - **HOLD/RETIRE:** if it fails, retain report and use calibrated simple baseline; MFKAN remains a diagnostic tool only.

**Deliverable:** updated `docs/tomographic-mfkan-sparsity-ablation-20261224.md` or successor, exact raw artifact path/SHA, and no claim upgrade.

### 3.4 RQ-G4/G5: G5 v0.4 resolution

The M2 exit requires one of two explicit states:

- **Executed:** independent Systems Resonance validator accepts a G5 package produced by one authorized run under the frozen v0.4 protocol, with all 9 cells, 26 opened groups, 4 sealed replication groups, controls, structured-subgroup caveat, and raw artifacts outside Git; or
- **Formally closed:** the owner records a decision not to execute, with rationale and preserved blocked status.

Either way, the plan includes:

1. Systems Resonance execution protocol v0.4 and preflight validator binding the merged `neural-geometry` producer commit and exact source hashes.
2. No model access or execution until the preflight validates absent outside-Git paths and a separate explicit one-shot authorization is recorded.
3. Any failure after authorization is preserved; no retry under the same protocol.

### 3.5 RQ-BIO: MC_Maze_Small v0.2 protocol

Current `neural-observatory` status: B0.22 operational-authorization workflow design is implemented, the pilot is closed, 10 human decision fields are unresolved, and every dataset split remains unconsumed. Therefore the biological M2 track has two ordering constraints:

1. Owner completes B0.22 operational decisions (identity evidence, approval verifier, seeds, external output root, abort/incident destination, evidence destination, separate execution/retention decisions).
2. Freeze a new v0.2 observer-frame protocol for `MC_Maze_Small` before any payload access. It must define channel-drop, trial-shuffle, time-shift, and cross-session controls; held-out subject/session separation; and claim ceiling (offline neural data, not clinical).
3. Only then consider FALCON M1 as a separate open-loop extension. FALCON results cannot be described as closed-loop or clinical.

### 3.6 RQ-REPLICATE: independent replication protocol

Use the `reliability-instrumentation` independent-author pattern (`v0.14`) as the governance template:

- external author receives only the replication kit (schemas, protocol, exact producer/verifier revisions, fixture inputs, expected qualitative outcomes, commands);
- external author produces source/package in their own environment;
- local verifier checks bytes, digests, contract conformance, declared independence metadata, and semantic result;
- independence review records a named reviewer and evidence URI;
- no local fixture, local second code path, or self-attestation substitutes for external evidence.

**M2 exit:** one completed external replication report at E4 and one external author-handoff exercise report.

---

## 4. Engineering agenda

### 4.1 Workstream E1 — Repository, contract, and reproducibility foundation

**Objective:** make the whole stack reproducible from clean checkouts and eliminate silent drift.

**Deliverables:**

- A machine-readable pin/digest ledger covering all repos:
  - repo, remote URL, `origin/main` commit, contract commit, schema digests, active runtime selection, adapter compatibility;
  - owners and update procedure;
  - drift check that fails when adapter pins trail a declared contract baseline or when `ofs-runtime` selection disagrees with its manifest.
- Clean-checkout validation runner (documented in `docs/validation.md` / repo Makefiles):
  - `neural-geometry`: `uv run pytest -q`, `uv run ng-validate-project-governance --repo-root .`;
  - `observer-frame-system`: `make check`;
  - `orion-cartography-suite`: `PYTHONPATH=src uv run --extra dev pytest -q`;
  - `distributed-knowledge-mesh`: edge-agent pytest, inference/orion pytest, `go test ./...`;
  - `systems-resonance`: G4 v0.4 + G5 v0.4 pytest and validators;
  - `neural-stratum`: `make check`.
- Maturity ledger and executable surface registry updates for every new slice.
- Secret/raw-payload/placeholder scans and hygiene checks before any M2 review.

**Acceptance:** all commands pass from clean worktrees, no undocumented entry points, no secrets or raw payloads in Git, and the pin ledger has zero unexplained drift.

### 4.2 Workstream E2 — Structural Observability and Neural Geometry algorithms

**Deliverables:**

1. **SOA v1 basis-credit / sparse-support report**
   - For each frame: row support count, mean active neighbors, node credit shares in backward-diffusion potential and ranking, dense-node share, telemetry-blind separation.
   - Additive schema/report; does not alter `ShadowRecord` core schema.
   - Negative controls: shuffled anomaly, time-permuted telemetry, root/parent censoring.
2. **Persistent homology adapter**
   - Deterministic Vietoris-Rips persistence for `beta_0`/`beta_1` with explicit distance-matrix and filtration contract; optional pinned `ripser`/`gudhi` path must fail closed if unavailable.
   - Synthetic known geometries: circle, line, tree, destructive projection, shuffled geometry.
   - Bottleneck stability check under declared perturbation radius.
   - Replace threshold-graph-only language in validators where the new path is authoritative.
3. **Behavior-manifold alignment**
   - Hellinger/Fisher distances over task-relevant output distributions; `rho_geo` alignment report; explicit fallback/abstention when output supports are sparse.
4. **MFKAN/BSpline diagnostics**
   - Preserve basis-credit report, firing-rate cap, activation-band ablation, and Bernoulli objective.
   - Resolve NG-2d decision under unchanged gates.

**Validation commands (current baseline):**

```sh
uv run pytest tests/test_bspline_mfkan.py tests/test_basis_credit.py \
  tests/test_tomographic_mlp_baseline.py \
  tests/test_tomographic_mfkan_training_runner.py \
  tests/test_tomographic_mfkan_comparison.py -q
uv run ng-validate-project-governance --repo-root .
```

### 4.3 Workstream E3 — DKM and Orion compute/inversion stack

**Deliverables:**

- A single canonical source for the shared analytical B-spline/MFKAN module instead of three hand-synced copies; if cross-repo packaging is not practical, add a byte/hash parity test that fails on drift.
- KAN-JSON v1.1 conformance fixtures for healthy, partial, and telemetry-blind snapshots; stitcher-go round-trip tests.
- `inference/invert_batch.py` shadow-gate contract and DKM/Orion parity benchmark kept in CI-friendly and full modes; artifacts metadata-only and digest recorded.
- Edge-agent Dockerfile/test-harness dependency completeness (complete dependency group or explicit dev requirements without silent missing packages).

**Acceptance:** DKM edge-agent tests, inference/orion tests, `stitcher-go` Go tests, and 4-way benchmark reproduce committed metrics within floating tolerance.

### 4.4 Workstream E4 — OFS Core and OFS Runtime release line

**Deliverables:**

- Reconcile the three versions:
  - tracked `observer-frame-system` source at frozen `0.1.0.dev12` (historical tests depend on this);
  - active `ofs-runtime` selection currently `0.1.0.dev15`;
  - isolated `0.2.0a1` candidate recorded in `ofs-runtime/runtime/release-candidates/`.
- Choose one governed release policy:
  - **Option A (recommended):** treat `0.2.0a1` as a historical isolated candidate and build the next candidate from the active dev15 release line using the governed release tool; or
  - **Option B:** complete release lock/SBOM/license/provenance for `0.2.0a1` and promote it through the release validation workflow.
- Refresh OFS adapter pins to the settled `neural-geometry` head after all M2 code merges.
- Keep `ofs-runtime` selection manifest, `core_release_constants.py`, SBOM, and runtime guard aligned.
- Exit gate: one reproducible OFS Core wheel/sdist, verified SBOM/provenance, tested adapter removal, and documented runtime selection.

**Non-negotiable:** never edit frozen historical preregistration locks or fake a version bump to make tests pass.

### 4.5 Workstream E5 — Neural Stratum → OFS L3 → InvariantComputer

**Deliverables:**

- End-to-end payload-free integration test using:
  - `neural_stratum_dev.soa_ofs_bridge.build_stratum_soa_ofs_bundle(...)` (`neural-stratum` `692c856`);
  - OFS `StructuralObservabilityV1ReferenceAdapter` / `NeuralStratumReferenceAdapter` (`observer-frame-system` `aa2b5e7` or later);
  - InvariantComputer `runtime/internal/scientificbundle` and Swift `NeuralAtlasScientificBundleValue` (`99d51ca`).
- One sealed `neural-atlas-bundle.v1` fixture with:
  - SOA v1 ShadowRecord digest;
  - Structural Spectrography v0.1 field series digest;
  - MFKAN/KAN-JSON v1.1 receipt digest;
  - Neural Geometry / Systems Resonance receipts at E0–E2 ceilings.
- Tamper, unknown-field, raw-payload marker, digest-mismatch, missing-OFS, and E3-ceiling rejection tests in Go and Swift.
- InvariantComputer UI assertions: `OFFLINE_REFERENCE` fallback, `VIEW_ONLY`, `executionState == DISABLED`, `Act` disabled, no action route.

**Acceptance:** all Go tests, Swift tests, bundle validator tests, and OFS adapter tests pass; no raw payloads in bundle.

### 4.6 Workstream E6 — Neural Atlas and InvariantComputer product proof

**Deliverables:**

- Real metadata-only `neural-atlas-bundle.v1` generated from validated receipts and launched in InvariantComputer.
- Automated verification of Frames / Atlas / Shadows / Tomology / Reconstruction / Evidence instruments, equivalent tables, hidden-failure disclosure, and claim-rung badges.
- `tests/test_neural_atlas_bundle.py`, `tests/test_neural_atlas_product_proof.py`, `tests/test_neural_atlas_release_review.py`, and macOS app checks as applicable.
- Keep existing uncommitted local flight-plan work isolated; it is not part of the OFS scientific bundle path without its own reviewed contract.

### 4.7 Workstream E7 — Reliability instrumentation and Orion platform

**Deliverables (Wave S3):**

- `reliability-instrumentation/mof_adapter.py`: additive SOA v1 support for `FrameRecord`/`MOFRecord`/`ShadowRecord` while preserving v0.8 frozen report digests.
- Carry `telemetry_observability`, `shadow_gap_detected`, and `telemetry_blind_nodes` through `structural_ablation.py` and `orion_capture_adapter.py`.
- `Orion-platform` API/UI projection with fail-closed abstention for unrecovered critical blind regions.
- Validation: reliability pytest, Orion-platform `go test ./...`, no v0.8 digest drift.

### 4.8 Workstream E8 — Operations, security, and governance

- Outside-Git lab root policy and checksum manifests for every raw run.
- Runbooks for model cache, authorization, rollbacks, and incident handling.
- Secret scanning, forbidden-marker scans, and replacement of stale local absolute paths with declared roots.
- One decision register for all one-shot authorizations; every attempt receipt append-only and never deleted.

---

## 5. Milestone program and sequencing

The sequence below is written in **weeks from M1/M2 kickoff**, with gates allowed to overlap only when they do not consume the same support.

### Phase 0 — Baseline lock (weeks 0–2)

1. Freeze M1 baseline in ADE-STE-001/002/003 and commit docs/ledgers.
2. Refresh OFS adapter pins to settled `neural-geometry` main; rerun `observer-frame-system make check`.
3. Create pin/digest ledger and clean-checkout validation script.
4. Record G5 current status (`valid_but_blocked`, no execution).

**Exit gate M2-G0:** docs/ledgers committed; all supported suites green; no unexplained dirty worktree or pin drift.

### Phase 1 — G5 consumer contract (weeks 1–5)

1. Add `systems-resonance` G5 v0.4 execution protocol, preflight receipt validator, and package validator bound to `neural-geometry` producer commit.
2. Add payload-free tests using fake Pythia-shaped runtime only.
3. Keep `execution_authorized = false`; no model cache access.

**Exit gate M2-G1:** independent consumer contract validates the producer without execution; v0.2/v0.3 refusal tests pass.

### Phase 2 — Wave S3 + SOA diagnostics (weeks 3–9)

1. Implement reliability-instrumentation v1 MOF/Shadow adapter and Orion-platform projection/abstention.
2. Implement SOA v1 node-support/credit report with negative controls.
3. Validate KAN-JSON v1.1 across Python, Go, and OFS schemas.

**Exit gate M2-G2:** reliability/Orion tests green; frozen v0.8 digests unchanged; SOA report deterministic and negative controls retained.

### Phase 3 — NG-2d and persistent homology/behavior alignment (weeks 5–14)

1. Execute NG-2d decision (Z3 support or preregistered small-support calibration); keep gate unchanged.
2. Implement Vietoris-Rips persistent homology + bottleneck stability fixtures.
3. Implement Hellinger/Fisher behavior distance and `rho_geo` alignment report.
4. Evaluate on known-geometry synthetic suite and, when authorized, real model/BCI data.

**Exit gate M2-G3:** NG-2 explicit decision; PH and alignment software validated or falsified with negative results preserved.

### Phase 4 — End-to-end evidence loop and product proof (weeks 8–16)

1. Wire Neural Stratum bridge → OFS L3 → InvariantComputer bundle import with one sealed fixture and tamper tests.
2. Generate Neural Atlas product proof from real validated receipts; verify `VIEW_ONLY` / `Act: DISABLED`.
3. Reconcile OFS release line and `ofs-runtime` selection.
4. Update Neural Atlas UI if evidence wiring requires it.

**Exit gate M2-G4:** one metadata-only bundle travels end-to-end; digest/tamper/UI invariants pass; OFS release line documented.

### Phase 5 — External generalization and biological track (weeks 10–22)

1. Run capacity-jump ladder across ≥4 model scales with controls.
2. Complete neural-observatory B0.22 human decisions; freeze MC_Maze_Small v0.2 protocol; evaluate with trial-shuffle/time-shift/dropped-channel controls.
3. Only if authorized, evaluate FALCON M1 as separate open-loop extension.
4. Record E3 evidence package and claim ceiling.

**Exit gate M2-G5:** at least one E3 external/cross-domain result, or an explicit preserved negative that closes the hypothesis without overclaim.

### Phase 6 — Independent replication and M2 audit (weeks 16–28)

1. Build replication kit for the strongest E3 claim using independent-author intake pattern.
2. External author consumes kit without producer state; local verifier checks report/digests.
3. Assemble ADE-STE-004 M2 audit report, manuscript packet, and artifact hash manifest.
4. Verify every M2 gate is pass or explicitly closed negative; update claim ledger.

**Exit gate M2-G6 (M2 achieved):** all M2-R/E/G gates satisfied or explicitly closed with preserved negative evidence and owner sign-off.

---

## 6. Deliverables catalog at M2

| Deliverable | Location / owner |
| --- | --- |
| M2 audit report `ADE-STE-004` | `neural-geometry/docs/reports/` |
| G5 v0.4 consumer protocol + validator + outcome | `systems-resonance/` |
| Persistent homology + Hellinger alignment package | `neural-geometry/` |
| NG-2d comparison + final MFKAN decision | `neural-geometry/` |
| Cross-model capacity ladder report | `neural-geometry/` |
| MC_Maze_Small v0.2 protocol/result | `neural-observatory/` + `neural-geometry/` |
| SOA v1 basis-credit report | `structural-observability-algorithms/` |
| Reliability/Orion shadow propagation | `reliability-instrumentation/`, `Orion-platform/` |
| OFS Core governed release + adapter locks | `observer-frame-system/`, `ofs-runtime/` |
| Sealed Neural Atlas bundle + InvariantComputer proof | `observer-frame-system/`, `invariantcomputer/` |
| External replication report | `reliability-instrumentation/` pattern + M2 package |
| Pin/digest ledger and validation matrix | `neural-geometry/docs/` |

---

## 7. Resource and capability requirements

### Compute and storage

- Existing local M5 Max/M5 Pro workstation lanes and cached Pythia-family models (70M–1.4B) are sufficient for software conformance and small-scale diagnostics.
- Multi-scale and larger-model runs require an explicit model-cache plan, outside-Git storage, and separate authorization; no H100/cloud spend is assumed or authorized by this plan.
- `MC_Maze_Small`/FALCON payloads must remain outside Git under the existing lab/data root; only metadata manifests may be committed.

### Human roles

- **Research lead (SNO / Neural Geometry):** hypotheses, protocol freezing, analysis, papers.
- **Systems Resonance owner:** consumer contracts, claim ledger, one-shot authorization register.
- **OFS Core lead:** schema versioning, adapters, release lock, SBOM/provenance.
- **Runtime / InvariantComputer lead:** `ofs-runtime`, Go runtime, Swift app, bundle import tests.
- **DKM / Orion lead:** KAN runtime, stitcher, inversion, parity benchmark.
- **Neural Observatory lead:** B0.22 operational decisions, MC_Maze/FALCON protocol, cross-domain evidence.
- **Governance / hygiene lead:** ledgers, pin drift, private artifact audits, publication review.
- **External replication author(s):** independent execution at E4.

### External dependencies

- Independent author/organization for E4 replication.
- MC_Maze/FALCON dataset access and licensing compliance (already tracked in neural-observatory B0.D1).
- Optional model family caches for cross-family validation.

---

## 8. Risk register

| Risk | Likelihood | Impact | Mitigation / stop rule |
| --- | --- | --- | --- |
| External replication cannot be coordinated | Medium | M2-R1 blocked | Prepare kit early; dry-run with a disconnected internal observer; recruit external author before Phase 6 |
| E3 generalization fails or is negative | Medium | Claim ceiling stays E2 | Preserve negative; do not retune thresholds; publish boundary |
| G5 execution creates misleading positive/negative | Medium | Scientific and governance risk | Independent consumer validator, frozen one-shot protocol, separate owner authorization, preserve outcome |
| Small-sample MFKAN calibration remains poor | High | NG-2 stays hold | Require Z3/grouped support or retire MFKAN; never relax gate |
| Persistent homology instability / compute cost | Medium | M2-R4 incomplete | Deterministic Vietoris-Rips on bounded frames; bottleneck stability tests; explicit subsampling rules |
| OFS pin/release drift | Medium | Integration break | Pin ledger, adapter removal tests, release-tool-only versioning |
| Raw payload or secret leaks into Git | Low | Severe | Outside-Git root, scans, validators; stop and rotate if breach |
| Neural Observatory B0.22 decisions remain unresolved | Medium | M2-R2 blocked | Get explicit owner decisions early; keep pilot closed until then |
| InvariantComputer local uncommitted work conflicts | Medium | S5 delay | Isolate flight WIP; integrate OFS bundle path under its own contract |
| Claim inflation in external-facing report | Medium | Reputational/scientific | Every claim names evidence stage and non-claims; ADE-STE-004 audit sign-off |

---

## 9. Immediate first ten actions (after this plan)

1. Commit `ADE-STE-001`, `ADE-STE-002`, and `ADE-STE-003` to `neural-geometry` docs and update `docs/plans/README.md`.
2. Create the pin/digest ledger and clean-checkout validation runner.
3. Refresh `observer-frame-system` adapter pins to `neural-geometry` `83be785` and revalidate `make check`.
4. Implement **A1**: Systems Resonance G5 v0.4 independent consumer protocol, preflight validator, and package validator.
5. Implement **B2**: reliability-instrumentation v1 MOF/Shadow adapter plus Orion-platform abstention.
6. Implement **B1**: SOA v1 sparse node-support/credit report with negative controls.
7. Implement **A3**: Vietoris-Rips persistent homology with synthetic known-geometry suite.
8. Implement **A3b**: Hellinger/Fisher behavior alignments and `rho_geo` report.
9. Implement **D1**: Neural Stratum → OFS L3 → InvariantComputer end-to-end sealed bundle fixture and tamper tests.
10. Run NG-2d decision on Z3 support or formally retain `hold_mfkan_as_diagnostic_runner` and retire MFKAN as a claim-bearing candidate.

---

## 10. M2 completion checklist

- [ ] M2-R1: independent E4 replication report received and verified.
- [ ] M2-R2: second model family and one non-LLM domain evaluated under separate preregistrations.
- [ ] M2-R3: G5 executed under authorized v0.4 protocol with preserved outcome, or formally closed.
- [ ] M2-R4: persistent homology + Hellinger alignment validated or explicitly falsified.
- [ ] M2-E1: all stack repos on governed releases with current pins, SBOM/provenance, and clean-checkout validation green.
- [ ] M2-E2: end-to-end sealed bundle imported read-only by InvariantComputer with tamper and `VIEW_ONLY` tests.
- [ ] M2-E3: external-facing contracts versioned and external author consumed replication kit.
- [ ] M2-G1: manuscript-grade M2 report and ADE-STE-004 audit complete.
- [ ] All negative results, refused authorizations, and unexecuted hypotheses preserved.
- [ ] No raw payloads, secrets, or private customer data in Git.

---

## 11. Prospectus: what M2 means

At M2, the project is no longer a promising internal instrument. It is a **reproducible, externally reviewed research platform** for asking whether a given observer frame preserves the structure it claims to expose. The compound asset is:

1. a formal, schema-governed observer-frame language across AI models, biological neural data, and operational systems;
2. a validated evidence chain from raw observation to sealed, read-only evidence in InvariantComputer;
3. a research record where positive, negative, and blocked results are all legible and citable; and
4. a community of external authors who can run the same instruments without privileged access.

That is the M2 maturity point: **scientifically externally validated, technically reproducible, governance-bounded, and ready for a separate M3 product decision.**

---

## 12. Execution log

- **2026-12-24:** Started Phase 3 research support (M2-R4) in `neural-geometry`:
  - added `src/neural_geometry/persistent_homology.py` with deterministic GF(2)
    Vietoris-Rips persistence for `beta_0`/`beta_1`, finite-diagram bottleneck distance,
    and a known-geometry circle/line/tree/destructive-projection suite;
  - added `src/neural_geometry/behavior_manifold.py` with Hellinger and Fisher-Rao
    distances, behavior distance matrices, Isomap geodesic distances, and `rho_geo`;
  - added tests `tests/test_persistent_homology.py` and `tests/test_behavior_manifold.py`.
  - No model weights or raw payloads were accessed; these are E1 software diagnostics.
- **2026-12-24:** Started Phase 0 pin refresh in `observer-frame-system` on local
  branch `codex/m2-baseline-pin-refresh`: updated `NEURAL_GEOMETRY_COMMIT` from
  `0896c3c` to current `neural-geometry` main `83be785`; adapter tests **37 passed**.
  This refresh was merged into OFS `main` at `995839a`.
- **2026-12-24:** Added the cross-stack pin/digest ledger
  `protocols/governance/stack_pin_ledger_v1.json`, validator/matrix builder
  `src/neural_geometry/stack_pin_ledger.py`, and tests `tests/test_stack_pin_ledger.py`.
  The validation matrix covers the nine core repositories and the active OFS runtime
  selection without executing commands; targeted geometry/governance suite **26 passed**.
- **2026-12-24:** Started Phase 2 / M2-R4 structural-observability support-credit report in
  `structural-observability-algorithms`: added
  `src/structural_observability/v1/support_credit.py` with observer support counts, dense-node
  share, credit concentration, telemetry-blind separation, and control-field summaries;
  full SOA suite **105 passed**.
- **2026-12-25:** Completed Phase 1 / A1 G5 v0.4 independent consumer contract in
  `systems-resonance` (merged `cd6588d`):
  - added `protocols/neural-geometry-pythia410m-g5-fixed-map-localization-execution.v0.4.json`,
    the consumer-authored execution binding that revalidates the blocked v0.4 design
    preregistration in memory on every call, digest-pins producer `neural-geometry`
    `215f786` (entrypoint `c079c573`, tests `8f73456c`), binds the attested Pythia-410M
    snapshot, holds all 17 authorization flags false, and records four
    producer-reconciliation items (record roster 270→234, design identity v0.2→v0.4,
    retired v0.3 readiness predecessor, authorization arming) required before any execution;
  - added `src/system_resonance/neural_g5_v04_execution.py` with fail-closed contract
    validation, consumer preflight receipt build/validate (blocked, self-hashed,
    absent outside-Git paths), and structural replay validation of a future completed
    234-record package against the v0.4 roster with retired-check rejection and
    no-raw-payload scanning;
  - added `tests/test_neural_g5_v04_execution.py` (**8 passed**), the
    `system-resonance-validate-neural-g5-v04-execution` entry point, and
    `docs/research/neural-geometry-g5-fixed-map-localization-execution-consumer-binding-v0.4.md`;
    full harness suite **222 passed, 1 skipped, 8 subtests passed**. No model load,
    record generation, or execution occurred; G5 remains blocked.
- **2026-12-25:** Completed the research-corpus writing line in `neural-geometry`:
  - added `writing/corpus-review-and-update-register-2026-12-25.md`, the per-paper
    status/errata register for the full prior corpus (two independent read-only review
    passes plus lead verification; prior papers preserved as dated predecessors);
  - added `writing/Structural_Neural_Observability_Comprehensive_Report_v1_0.md`, the
    consolidated academic program report through 2026-12-25 under ngw guardrails
    (formal-v1 metrics, G4 v0.4/G5 v0.4/NG-2/SOA v1/OFS evidence state, dedicated
    negative-results and falsifiability sections, closing claim narrower than opening);
  - added additive 2026-12-25 evidence-status banners to `writing/v1_3_scientific_draft.md`,
    `writing/Neural_Geometry_v1_3_Monograph.md`, and
    `writing/neural_geometry_second_drafts/neural_geometry_second_drafts_combined.md`,
    and updated `writing/README.md`.
- **2026-12-25:** Completed Phase 1 / D1 end-to-end chain proof (M2-E2):
  - `neural-stratum` (`6df3e6a`): added
    `src/neural_stratum_dev/neural_atlas_bundle_export.py`, a deterministic exporter
    that runs `build_stratum_soa_ofs_bundle` on a fixed six-node synthetic world
    (telemetry-blind `n2` via staleness, `n4` via non-admission) and assembles a
    metadata-only `neural-atlas-bundle.v1` fixture binding real bridge content
    digests, the G4 v0.4 receipt (`9c891826`), the G5 v0.4 preregistration
    (`85ccae42`, `valid_but_blocked`), the NG-2 MFKAN evaluation
    (`hold_mfkan_as_diagnostic_runner`), and the OFS KAN-JSON v1.1 surrogate-receipt
    schema digest with explicitly placeholder metrics; added
    `tests/test_neural_atlas_bundle_export.py` (deterministic regeneration pinned to
    the fixture SHA-256, blind semantics, import-contract shape, reference digests)
    and registered it in the Stage 0B static inventory; full suite **1106 passed**,
    `make check` PASS; regenerated the Stage 0B readiness receipt.
  - `invariantcomputer` (`40a4acc`, fast-forward push to `main` because the local
    main checkout holds unrelated uncommitted owner WIP): replaced
    `fixtures/neural-atlas-bundle.v1.json` with the chain-produced fixture
    (`ofsCoreVersion` `0.1.0.dev12`), added `runtime/internal/scientificbundle/import_chain_test.go`
    (14 tamper rejections), strengthened `import_test.go` chain assertions, updated
    the Swift supervisor integration expectation, and documented provenance in
    `docs/NEURAL_ATLAS_SCIENTIFIC_BUNDLE_IMPORT.md`; Go module **15 packages ok**;
    `make session-integration` imports the fixture read-only through the real runtime.
- **2026-12-25:** Completed Phase 1 / A2 NG-2d MFKAN pass-or-retire decision in
  `neural-geometry` (no new inference):
  - added `protocols/measurement_contracts/tomographic_mfkan_ng2d_decision_v0.json`,
    the preregistered decision contract binding the NG-2 evaluation doc
    (`0a9bff75`, bannered), the sparsity ablation doc (`6c5d3092`, bannered), and the five digest-pinned
    outside-Git lab artifacts, freezing the seven-variant roster and the
    `tomographic_mfkan_escalation_gate_v0` gate (no relaxation, no rerun, no new
    inference);
  - added `src/neural_geometry/tomographic_mfkan_ng2d_decision.py` with fail-closed
    contract validation and deterministic disposition rendering (any gate pass
    retains; all-hold retires pending a separate Z3-scale preregistration);
  - added `tests/test_tomographic_mfkan_ng2d_decision.py` (**6 passed**) and the
    `ng-validate-tomographic-mfkan-ng2d-decision` entry point;
  - rendered the disposition once from the bound evidence:
    **`retired_from_tomographic_observer_line_pending_z3`** — all seven frozen
    variants hold the gate and the explicit BCE MLP baseline (`0.983333` primary,
    `0.975000` LOMO, `0.887500` LOFO) remains ahead. Receipt preserved outside Git
    at `reports/2026-12-24-ng2-bspline-mfkan-evaluation/ng2d_disposition_receipt.json`
    (SHA-256 `ddebf7d1…`); the diagnostic-runner and DKM/Orion
    continuous-regression roles are unchanged; documented in
    `docs/validation.md` and additive banners on both tomographic docs.
- **2026-12-25:** Completed Phase 3 / A3 M2-R4 geometry diagnostics validation in
  `neural-geometry`:
  - added `src/neural_geometry/geometry_diagnostics_report.py` wiring
    `persistent_homology` and `behavior_manifold` into a fail-closed report with
    three preregistered gate families: sentinels (circle `beta_1 = 1`;
    line/tree/destructive-projection `beta_1 = 0`), count stability
    (bottleneck `0.3752 <= 0.7654` chord bound at 8→16; `0.1941 <= 0.3902` at
    16→32), and behavior alignment (`rho_geo` matched `0.9855` vs shuffled
    `-0.1560`, minimum `0.5`);
  - added `tests/test_geometry_diagnostics_report.py` (**5 passed**) and the
    `ng-geometry-diagnostics-report` / `ng-validate-geometry-diagnostics-report`
    entry points; documented in `docs/validation.md`; executable surface registry
    refreshed to 290 entry points. This closes the A3/A3b validation slice
    (synthetic conformance; no model evidence).
- **2026-12-25:** Completed Wave S3 B1-refresh and B2-core in
  `reliability-instrumentation` (merged `412edc3`, 242 passed, lint clean):
  - the upstream SOA v1.0 adapter (`mof_adapter_v1.py`) landed independently at
    `d935c9d`; refreshed its `UPSTREAM_V1_COMMIT` from `7970629` to SOA main
    `df165f42a6f834601f391d5d3dd3caa0d2e7d86c` (support-credit line), preserving
    all v0.8 frozen digests;
  - propagated the SOA v1 shadow vocabulary through `structural_ablation.py`:
    every topology result's `visibility` block now carries `telemetry_blind_nodes`
    (roots with structurally invisible trial records), `shadow_gap_detected`,
    `telemetry_observability` (per-root 0/1 support map), and
    `telemetry_observability_method = structural_ablation_root_visibility_v1_mapping`,
    with the v0.6 visibility schema extended additively, a new propagation test,
    and the frozen report digest updated to `80a026fe…` (deliberate additive
    contract evolution, schema validation passing);
  - fixed two upstream lint errors (unused import, line length);
  - `orion_capture_adapter.py` and the Orion-platform abstention surface remain
    on the owner's divergent WIP branch (`codex/horizon-reliability-projection-p0.1`,
    `feature/horizon-ui-rendering-rebuild`) and were not touched; they stay open
    for the owner line. `reliability-instrumentation` added to the stack pin ledger.
- **2026-12-25:** Authored the full academic research paper
  `writing/Structural_Neural_Observability_Academic_Paper_v1_0.md` from the
  comprehensive report: Chicago notes–bibliography style with 71 discursive
  footnotes and six endnotes, formal-v1 definitions and equations, exact
  result tables, negative-results register, threats to validity, falsifiability
  table, reproducibility checklist, exact command appendix, and claim-to-
  artifact index. Registered in `writing/README.md` and the corpus register.
- **2026-12-25:** Completed M2-R1/M2-E3 Slice A6 external replication kit
  (authoring inputs only) in `neural-geometry`:
  - added `src/neural_geometry/replication_kit.py` with
    `validate_replication_kit_spec`, `build_replication_kit`,
    `validate_replication_kit`, CLI builder `ng-build-replication-kit`, and
    fail-closed validator `ng-validate-replication-kit`;
  - added the frozen kit spec
    `protocols/governance/replication_kit_spec_v1.json`
    (`sno_formal_metrics_v1_replication_kit` v1.0.0) for the
    `sno_formal_metrics_v1_reference_contract` E1 claim, with exact source
    digests, expected reference values, read-only allowlisted commands,
    independence rules, stop conditions, and deprecation policy;
  - added `tests/test_replication_kit.py` (17 tests) covering spec rejections,
    deterministic outside-Git kit builds, untracked/dirty refusals, digest and
    manifest tamper rejection, prohibited markers, malformed-kit safety,
    injected command-runner execution, and CLI exit codes;
  - kits are written outside Git only, contain no model access, raw payloads,
    or claim-bearing results, set `required_disposition` to `abstain`, and do
    not claim E3/E4 evidence; an independent external author and independence
    review remain outstanding;
  - refreshed `protocols/governance/executable_surface_registry_v1.json` to
    292 package entry points and documented the commands in
    `docs/validation.md`;
  - validation: `uv run pytest tests/test_replication_kit.py
    tests/test_project_governance.py tests/test_validate_stage.py -q`
    (**28 passed**); `uv run ng-validate-project-governance --repo-root .`
    (**valid=true**, 292 entry points); `uv run pytest
    tests/test_formal_metrics.py -q` (**35 passed**); `uv run python
    scripts/validate_stage.py no-model` (**1600 passed**, all stage checks
    passed); real outside-Git build via `uv run ng-build-replication-kit
    --repo-root . --spec
    protocols/governance/replication_kit_spec_v1.json --output <outside-git>`
    and `uv run ng-validate-replication-kit --kit-dir <outside-git>
    --repo-root . --run-commands` (**valid=true**, both commands matched exit
    code 0).
