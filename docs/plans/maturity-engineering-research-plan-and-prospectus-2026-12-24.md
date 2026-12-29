# ADE-STE-002 — Engineering and Research Plan and Prospectus toward Maturity Point M1

| Field | Value |
| --- | --- |
| Document ID | `ADE-STE-002` |
| Title | Engineering and Research Plan and Prospectus toward Maturity Point M1 |
| Date | 2026-12-24 |
| Status | Proposed plan; no execution authorization created by this document |
| Companion | `ADE-STE-001` Research Body and Stack Status Report |
| Evidence posture | Current state is E0–E2 only where explicitly stated; target is one bounded E3 result plus E4-ready replication package |
| Authority | `NO_AUTHORITY` |

## 0. Executive summary

We are at **Maturity Point M0**: a heavily instrumented research harness with strong
contract discipline, a bounded exact-roster E2 anchor (G4 v0.4), multiple E1 software
bridges, and one end-to-end metadata/evidence chain still under construction.

The next maturity target is **Maturity Point M1: the Governed Cross-Stack Evidence Loop
(GCEL-1)**. M1 is reached when one bounded research claim can travel from a preregistered
question through model or system observation, SOA/SNO analysis, DKM/Orion surrogates,
OFS-sealed metadata-only evidence, Neural Stratum / OFS L3 export, and InvariantComputer
read-only inspection with:

1. no raw payloads or secrets in Git;
2. exact, current commit and digest pins across the stack;
3. every gate either passed or preserved as a visible negative;
4. at least one **E3** result on held-out or external support; and
5. an independent replication package that a separate author can consume without access
   to untracked producer state.

M1 does not claim general system resonance, production steering, safety certification,
medical/biological validity, or universal neural interpretability. Those are M2/M3
targets or explicit non-goals.

The critical path is:

1. **G5 v0.4 consumer contract** in `systems-resonance` binding the already-merged
   `neural-geometry` guarded producer — payload-free and fail-closed, no execution.
2. **NG-2 MFKAN/Z3 decision** — either the Bernoulli MFKAN beats the unchanged grouped
   gate at Z3 support, or it is retired in favor of a calibrated baseline.
3. **Wave S3 reliability propagation** — SOA v1 MOF/Shadow metadata into
   `reliability-instrumentation` and `Orion-platform`.
4. **Wave S4/S5 integration proof** — Neural Stratum bridge → OFS L3 adapter →
   InvariantComputer read-only bundle import with digest/tamper tests.
5. **NG-4 persistent homology + behavior alignment** and **NG-3 capacity-jump ladder**.
6. **NG-5 biological cross-domain validation** and **independent replication**.

## 1. Maturity ladder

| Level | Name | Definition | Current status |
| --- | --- | --- | --- |
| `M0` | Instrumented research harness | Contracts, validators, synthetic controls, local model smokes, E1/E2 exact-roster anchors, partial cross-repo bridges | **Current** |
| `M1` | Governed cross-stack evidence loop | One bounded claim travels end-to-end through SOA/SNO → DKM/Orion → OFS → Neural Stratum → InvariantComputer; one E3 result; independent replication kit; all stack validation green | **Target of this plan** |
| `M2` | Externally validated research platform | Independent E4 replication of a core SNO claim; multiple model families and a non-LLM domain; release-quality Neural Atlas / InvariantComputer evidence workflow | Later |
| `M3` | Governed operational research product | Deployable, policy-bounded monitoring/guardrail product with audited authority separation | Out of scope until explicit product program |

### 1.1 M1 objective exit criteria

| ID | M1 criterion | Evidence | Owner |
| --- | --- | --- | --- |
| M1-R1 | One bounded claim reaches **E3** on held-out external benchmark or domain data, with preregistration frozen before values | Systems Resonance + Neural Geometry package | Research lead |
| M1-R2 | G5 v0.4 has an independent consumer protocol/validator/preflight; it either has no execution (explicit deferral) or one authorized execution with preserved pass/fail | Systems Resonance + Neural Geometry reports | Systems Resonance |
| M1-R3 | NG-2 has an explicit decision: MFKAN passes the existing grouped LOMO/LOFO + MLP-baseline gate, or the calibrated baseline is selected; no gate is relaxed | `tomographic_mfkan_comparison.py` report | Neural Geometry |
| M1-R4 | Persistent homology (`beta_0`, `beta_1`) replaces threshold-graph proxy for topology claims and is validated on synthetic known geometries | `neural-geometry` module + tests + report | Neural Geometry |
| M1-R5 | One non-LLM cross-domain result on `MC_Maze_Small` v0.2 held-out protocol with shuffled/shifted/dropped-channel controls | `neural-observatory` + Neural Geometry report | Cross-domain lead |
| M1-E1 | All seven core repositories have clean, pushed `main` heads, current cross-repo pins, and a recorded single-command validation matrix | Repository validation ledger | Engineering lead |
| M1-E2 | `neural-stratum` → OFS L3 adapter → `invariantcomputer` scientific bundle import passes end-to-end digest, tamper, and `VIEW_ONLY` / `Act: DISABLED` tests | Cross-repo integration receipts | Stack lead |
| M1-E3 | `reliability-instrumentation` and `Orion-platform` carry SOA v1 `telemetry_observability`, `shadow_gap_detected`, and `telemetry_blind_nodes` with fail-closed abstention | pytest + Go tests | Reliability lead |
| M1-E4 | OFS Core release line is coherent: adapter pins current, one governed wheel/sdist with SBOM/provenance, and `ofs-runtime` selection documented | OFS release lock + runtime manifest | OFS lead |
| M1-G1 | No raw weights, activations, prompts, secrets, or private customer data in Git; all lab outputs outside Git with hashes | Hygiene audit | Governance lead |
| M1-G2 | ADE-STE-001/002, maturity ledger, executable surface registry, and validation docs match implemented surfaces | `ng-validate-project-governance` and repo validators | Governance lead |
| M1-G3 | Independent replication kit exists for the E3 claim and has been consumed in a dry-run by a disconnected environment | Replication kit manifest + exercise report | Research lead |

### 1.2 Maturity point beyond M1: M2 (Externally Validated Research Platform)

**M1 is the end of internal integration; M2 is the point where the research claim is no
longer merely internally reproducible.** M2 requires independent external replication and
cross-domain generalization while the software stack remains governed and read-only.

| ID | M2 criterion | Evidence |
| --- | --- | --- |
| M2-R1 | One core SNO claim reaches **E4** through independent replication by a separate author/environment with no access to producer state | Signed or receipted external replication report + package hashes |
| M2-R2 | At least two model families and one non-LLM domain reproduce the observer-frame result under separate preregistered protocols with negative controls | Model-family comparison + `MC_Maze_Small`/FALCON package |
| M2-R3 | G4/G5 scientific line is resolved: G5 is either executed once under an authorized v0.4 protocol with the outcome preserved, or formally closed; no unresolved “eligible but unexecuted” state | Systems Resonance claim ledger |
| M2-R4 | Persistent homology and behavior-manifold alignment are validated on known geometries and real data; simulation-only steering-degradation predictions are evaluated or explicitly falsified | Neural Geometry reports + raw artifact hashes outside Git |
| M2-E1 | Stack is on governed, versioned releases: OFS Core release line, active `ofs-runtime` selection, reliability/Orion propagation, Neural Stratum, and InvariantComputer all pinned, SBOM/provenance checked, and green from clean checkout | Release locks + full validation matrix |
| M2-E2 | InvariantComputer / Neural Atlas is a production-grade read-only evidence workspace for real sealed bundles, with tamper/missing-evidence failure tests and no action path | UI/runtime verifications |
| M2-E3 | Public or external-facing contracts are stable and versioned, with a deprecation policy and at least one external author consuming the replication kit | Contract catalog + external author handoff report |
| M2-G1 | A manuscript-grade technical report or paper states exact claims, boundaries, negative results, observer frames, and reproducibility instructions without overclaiming | Publication packet |

**M2 is not yet a commercial product.** It is a validated research platform that can be
used by external collaborators and reviewers without granting them access to private lab
state.

### 1.3 Maturity horizon beyond M2: M3 (Governed Operational Research Product)

**M3** is a deployable, policy-bounded research/observability product for real operators.
It requires an explicit product program beyond this research repo: multi-tenant identity,
security and support posture, policy-enforced authority separation, operational SLAs,
customer pilots, and legal/commercial validation. None of M3 is claimed or authorized by
M1 or M2. It remains the horizon, not the current target.

## 2. Current position and gap matrix

| M1 criterion | Current evidence (2026-12-24) | Gap | Closing slice |
| --- | --- | --- | --- |
| M1-R1 | G4 v0.4 exact-roster E2 pass (`0.419148 <= 0.50`, `p = 0.000999`); no E3 yet | Cross-model and external held-out validation | A3, A4, A5, A6 |
| M1-R2 | G5 v0.4 preregistration `fa7584d` + guarded producer `4b1f4c3`; no consumer execution protocol or one-shot authorization | Independent Systems Resonance execution protocol, preflight, package validator | A1 |
| M1-R3 | NG-2 Bernoulli improves LOMO to `0.950000`, cap variant `0.958333`, but MLP baseline remains stronger; nested calibration negative | Decide with Z3 support or retire MFKAN | A2 |
| M1-R4 | Threshold-graph proxies in supported module; no Vietoris-Rips persistence implementation | Persistent homology + stability tests + topology claims wiring | A3 |
| M1-R5 | `neural-observatory` contracts and earlier `MC_Maze_Small` calibration readout; no held-out v0.2 protocol | Frozen held-out protocol + shuffle/time-shift/dropped-channel controls | A5 |
| M1-E1 | Core repos mostly clean and green; several docs/pins still drift | Automated pin/digest drift check + clean-checkout matrix | E1, E2 |
| M1-E2 | `neural-stratum` bridge `692c856`; OFS L3 adapter on `aa2b5e7`; `invariantcomputer` import `99d51ca` | End-to-end payload-free integration test and fixture | D1, D2 |
| M1-E3 | MOF adapter still pins pre-M0 SOA commit `8e82575` | Additive v1 adapter and shadow propagation | B2 |
| M1-E4 | OFS main `aa2b5e7` tracks dev12 adapter work; active runtime selects dev15; isolated `0.2.0a1` candidate recorded | Coherent release-line decision and current pins | C1, C2 |
| M1-G1 | Policy exists; raw lab artifacts are outside Git | Repeatable hygiene scan and evidence | E4, E5 |
| M1-G2 | `neural-geometry` governance valid; report docs not yet committed | Update ledgers/document indexes at each merge | E3 |
| M1-G3 | Independent author kit/external replication contracts exist in reliability stack; not yet a Neural Geometry E3 package | Build one claim's replication kit and exercise | F1 |

## 3. Research plan beyond the next slice

### 3.1 Research questions and hypotheses

| ID | Hypothesis / question | Current anchor | Decision rule |
| --- | --- | --- | --- |
| `H-G4` | A frozen formal-v1 map from G3/G4 observables predicts held-out G4 evaluation under prompt-text firewall and exact roster | **E2 pass** at `0.419148` macro normalized RMSE | Independent replication required for E4 |
| `H-G5` | Fixed-map localization on the G5 nine-cell observer grid exceeds frozen controls without refitting G4 | G5 v0.4 preregistration valid; not executed | Consumer contract must be merged first; one-shot only with explicit authorization |
| `H-FRAME` | Projection Shadow Error (`PSE_v1`) and `PS_v1 = 1 - clip(PSE_v1)` predict when an observer frame fails to preserve structure | Formal v1 software implemented; synthetic controls only | Pre-register frame comparison + external/held-out data before E3 claim |
| `H-PH` | Persistent homology (`beta_0`, `beta_1`) distinguishes cyclic, line, and tree geometry and is stable under declared bottleneck perturbations | Threshold-graph proxies only | Must pass known-geometry synthetic suite and negative controls before real-model claims |
| `H-GEO` | Activation-manifold geodesics align with behavior-manifold Hellinger/Fisher distances (`rho_geo`) and predict off-manifold steering degradation in simulation-only evaluations | Contracts and smoke plumbing | No steering claim until SNO frame fidelity is E3 |
| `H-CAP` | Structural signatures and normalized cyclic margins generalize across ≥4 model scales and survive label-shuffle, prompt-permutation, and random-projection controls | Capacity-jump contracts/seed reservations only | No scaling claim from tiny roster; require held-out model scale |
| `H-BIO` | Same observer-frame metrics transfer to biological neural data (`MC_Maze_Small`, then `FALCON M1`) | Prior calibration readout only; no held-out v0.2 protocol | Held-out protocol frozen before reading; negative result retained |
| `H-SPARSE` | A sparse local basis can preserve function while concentrating credit; basis-credit diagnostics and rate caps are useful surrogate diagnostics, not proof of model neuron interpretability | Implemented basis-credit report, firing cap, Bernoulli MFKAN; NG-2 gate holds | Only claim if grouped gate passes unchanged; otherwise report as negative |

### 3.2 Slice A1 — G5 v0.4 independent consumer contract (immediate)

- **Repos:** `systems-resonance` (primary), `neural-geometry` (producer reference).
- **Deliverables:**
  - `neural-geometry-pythia410m-g5-fixed-map-localization-execution.v0.4.json` in
    `systems-resonance/protocols/`;
  - independent package validator and preflight receipt validator matching the producer's
    expected protocol IDs, nine-cell grid, 26 opened groups, four sealed replication groups,
    model attestation, and absent outside-Git paths;
  - tests for refusal of v0.2/v0.3 and tampered receipts;
  - governance entry if a new command or surface is added.
- **Validation:** payload-free unit tests; G4 v0.4 replay; G5 v0.4 preregistration;
  `ng-validate-project-governance` in `neural-geometry`; `systems-resonance` tests.
- **Stop condition:** do not invoke `ng-run-system-resonance-g5-localization`, do not read
  model cache or weights, and do not mark G5 executed.

### 3.3 Slice A2 — NG-2d MFKAN likelihood/calibration decision at Z3 support

- **Repos:** `neural-geometry` (+ sync to Orion/DKM if shared core changes).
- **Deliverables:**
  - define the Z3 grouped-support dataset contract or a preregistered small-support
    calibration procedure;
  - evaluate Bernoulli MFKAN + firing cap + Platt/isotonic on grouped LOMO/LOFO and the
    explicit MLP baseline;
  - either pass the unchanged gate or record a final negative and select the calibrated
    simple baseline;
  - keep raw outputs outside Git and update `docs/tomographic-mfkan-sparsity-ablation-*.md`.
- **Validation:** full `uv run pytest -q`; comparison artifact hash; governance valid.
- **Decision rule:** no gate threshold relaxation; passing requires grouped model and family
  accuracy beating both simple baselines and the explicit MLP baseline.

### 3.4 Slice A3 — Persistent homology and Hellinger behavior-manifold alignment (NG-4)

- **Repos:** `neural-geometry` (primary), `neural-observatory` (cross-domain input).
- **Deliverables:**
  - deterministic Vietoris-Rips persistence adapter (pure NumPy or pinned optional
    `ripser`/`gudhi` path with fail-closed unavailability);
  - persistence lifetime, bottleneck stability checks, and `beta_0`/`beta_1` summaries;
  - known-geometry synthetic suite: circle -> `beta_1 = 1`, line/tree -> `beta_1 = 0`,
    destructive projection control;
  - Hellinger/Fisher behavior distances over task-relevant output distributions and `rho_geo`
    alignment report;
  - replacement of threshold-graph proxies only where the validator explicitly names the
    new implementation.
- **Validation:** synthetic topology tests, existing benchmark contracts unchanged,
  metadata-only report.

### 3.5 Slice A4 — Capacity-jump multi-scale ladder (NG-3)

- **Repos:** `neural-geometry` (+ cached open-weight models).
- **Deliverables:**
  - execute the capacity-jump pipeline across at least four model scales using pinned
    offline checkpoints;
  - report `PSE_v1`, `PS_v1`, normalized cyclic margins, OSTER reconstruction, and MFKAN
    active-query efficiency;
  - negative controls: label shuffle, prompt permutation, random projection;
  - no claim if model scale is confounded or model access is not pinned.
- **Validation:** each scale's preregistration, seed reservation, and outside-Git artifact
  manifest must pass before reading outputs.

### 3.6 Slice A5 — Biological cross-domain validation (`MC_Maze_Small` v0.2, then FALCON M1)

- **Repos:** `neural-observatory`, `neural-geometry`.
- **Deliverables:**
  - freeze a v0.2 held-out protocol before reading new MC_Maze values;
  - evaluate observer-frame metrics with trial shuffle, time shift, and dropped-channel
    partial-observability shadow tests;
  - only after MC_Maze v0.2 passes or produces a retained negative, open FALCON M1 under a
    separate protocol.
- **Claim ceiling:** cross-domain software/empirical result, not medical or clinical validity.

### 3.7 Slice A6 — Independent replication kit for the first E3 claim

- **Repos:** `reliability-instrumentation` external replication instruments,
  `neural-geometry`, `systems-resonance`.
- **Deliverables:**
  - a self-contained package containing schema, fixture, exact code revision, protocol,
    checksums, expected pass/fail table, and instructions that require no untracked producer
    state;
  - an author-handoff exercise proving a disconnected consumer can verify the package;
  - a signed/receipted replication outcome report.
- **M1 exit:** replication kit consumed in a dry-run; external publication/independent author
  remains M2.

## 4. Engineering plan beyond the next slice

### 4.1 Track B — SOA, DKM, Orion, reliability propagation

#### B1. SOA v1 basis-credit and sparse-support report

- Add a metadata-only observer-support/credit report to SOA v1 output, aligned with the
  Goodfire-inspired MFKAN basis-credit vocabulary: row support count, dense-node share,
  node credit concentration, telemetry-blind separation.
- Keep `ShadowRecord` schema evolution separate and additive.
- Exit gate: deterministic report, shuffled-anomaly and time-permuted negative controls,
  OFS adapter can bind the new report without importing SOA runtime.

#### B2. Wave S3 — reliability-instrumentation and Orion-platform

- Upgrade `mof_adapter.py` additively to accept both v0.2 and SOA v1
  `FrameRecord`/`MOFRecord`/`ShadowRecord`, preserving v0.8 frozen output digests.
- Carry `telemetry_observability`, `shadow_gap_detected`, and `telemetry_blind_nodes`
  through `structural_ablation.py` and `orion_capture_adapter.py`.
- Propagate additive shadow/fidelity/claim-rung fields into `Orion-platform` API/UI
  projections with fail-closed abstention on unrecovered critical blind spots.
- Exit gate: `pytest` in `reliability-instrumentation`, `go test ./...` in
  `Orion-platform`, and no change to v0.8 frozen digests.

#### B3. KAN-JSON v1.1 contract finalization

- Keep the additive v1.1 fields (`normalization`, `fidelity_tier`,
  `telemetry_observability`, `validation_rmse`, `uncertainty`) stable across DKM edge,
  stitcher-go, Orion, and OFS adapter schemas.
- Add a schema-level conformance fixture that validates both healthy and telemetry-blind
  payloads.
- Exit gate: Python tests + Go tests + JSON Schema Draft 2020-12 validation.

#### B4. DKM/Orion parity benchmark hardening

- Keep the matched 4-way benchmark reproducible and metadata-only.
- Add CI-friendly tiny mode plus full analysis artifact.
- Preserve the committed 4-way readout and report whenever shared-core code changes.
- Exit gate: deterministic metrics within floating tolerance and no raw payloads.

### 4.2 Track C — OFS release and runtime

#### C1. OFS pin and release-line reconciliation

- Refresh OFS adapter pins to the final `neural-geometry` main revision once the round of
  merges settles; record exact digest changes.
- Decide whether the isolated `0.2.0a1` candidate remains a meaningful step against active
  OFS Core `0.1.0.dev15`; if not, close that candidate as historical and build the next
  candidate from the current governed release tool.
- Never edit frozen historical preregistration locks to make a version bump pass.

#### C2. OFS Runtime selection

- Keep the active selection manifest, constants, SBOM/provenance, and runtime guard
  consistent.
- Only promote a new Core release after its release lock, SBOM, license inventory,
  provenance, and full runtime test suite pass.

### 4.3 Track D — Neural Atlas and InvariantComputer

#### D1. Neural Stratum → OFS L3 → InvariantComputer end-to-end proof

- Use `neural-stratum` `692c856`, OFS adapters `aa2b5e7` (or later), and
  `invariantcomputer` `99d51ca`.
- Produce one metadata-only `neural-atlas-bundle.v1` fixture, seal it through OFS, and
  import it read-only in InvariantComputer.
- Exit gate: digest/tamper rejection tests and UI invariant tests for `VIEW_ONLY` and
  `Act: DISABLED`.

#### D2. InvariantComputer read-only instruments

- Wire real OFS-sealed bundles into Frames / Atlas / Shadows / Tomology / Reconstruction /
  Evidence surfaces.
- Keep `OFFLINE_REFERENCE` fallback explicit and never expose an action path.
- Separately review the pre-existing local uncommitted flight-plan work before any
  integration; do not mix it with the OFS bundle path without its own contract.

#### D3. Neural Atlas read-model and product proof

- Generate metadata-only Neural Atlas report bundles from real validated receipts.
- Validate accessible navigation, hidden-failure disclosure, and claim-rung badges.
- Exit gate: `tests/test_neural_atlas_bundle.py`,
  `tests/test_neural_atlas_product_proof.py`, governance validation.

### 4.4 Track E — Governance, reproducibility, operations

#### E1. Clean-checkout validation matrix

A single documented command sequence per repo:

```sh
# neural-geometry
uv run pytest -q
uv run ng-validate-project-governance --repo-root .

# observer-frame-system
make check

# orion-cartography-suite
PYTHONPATH=src uv run --extra dev pytest -q

# distributed-knowledge-mesh
(cd services/edge-agent-python && uv run --with pytest --with numpy --with torch \
  --with jsonschema --with pykan==0.0.5 --with scipy --with scikit-learn \
  --with protobuf --with nats-py pytest -q)
PYTHONPATH=. uv run --with pytest --with numpy --with torch --with jsonschema \
  --with pykan==0.0.5 --with scipy --with scikit-learn pytest inference/tests -q
(cd services/stitcher-go && go test ./...)

# systems-resonance
uv run --locked --with pytest pytest tests/test_neural_g4_v04.py \
  tests/test_neural_g5_v04.py -q

# neural-stratum
make check
```

Additional cross-repo commands must be added to the applicable `docs/validation.md` or
`Makefile` ledger when a new executable surface lands.

#### E2. Cross-repo pin and digest drift control

- Maintain one ledger mapping each repo to its remote `main`, contract commit, schema digests,
  and active runtime selection.
- Fail a pre-release check when an adapter's pinned contract digest differs from the target
  schema or when a candidate manifest points at a superseded OFS revision.

#### E3. Evidence and documentation governance

- Update `ADE-STE-001`, `ADE-STE-002`,
  `docs/validation.md`, maturity ledgers, and executable-surface registries with every
  feature merge.
- Prefer explicit negative results over deleting historical artifacts.

#### E4. Resource, runbook, and rollback plan

- Keep all raw artifacts under `$NG_LAB_ROOT/` or another
  declared outside-Git root.
- Record model cache, CPU/GPU/time estimates, and outside-Git output paths for every
  authorized run.
- Roll back production/runtime changes by reverting the governed release selection, never
  by deleting consumed scientific attempt receipts.

#### E5. Security and hygiene

- No credentials, tokens, weights, activations, raw prompts, or private customer data in
  Git.
- Run secret/placeholder/path scans before every completion.
- Preserve `NO_AUTHORITY` and `execution_authorized=false` unless a separate explicit
  authorization is recorded.

## 5. Sequencing and milestones

### Phase 0 — Baseline lock (days 0–3)

1. Keep ADE-STE-001/002 and all docs in the tracked repo.
2. Refresh OFS pin to the settled `neural-geometry` head and rerun `make check`.
3. Update maturity ledger and validation docs for the new basis-credit/Bernoulli surfaces.
4. Tag the current validated baseline in a local release note.

### Phase 1 — Immediate contract closure (days 4–21)

1. **A1** G5 v0.4 independent consumer contract, preflight, and package validator in
   `systems-resonance`.
2. **A2** NG-2d decision run on cached/Z3 support with fail-closed gate.
3. **B2** Wave S3 reliability-instrumentation addapter and Orion-platform projection.

### Phase 2 — End-to-end evidence loop (days 22–60)

1. **D1/D2** Neural Stratum → OFS L3 → InvariantComputer read-only end-to-end bundle.
2. **B1** SOA basis-credit / sparse-support report.
3. **E1/E2** Clean-checkout validation matrix and pin/digest drift control.

### Phase 3 — Research maturation (days 61–120)

1. **A3** Persistent homology + Hellinger behavior alignment.
2. **A4** Capacity-jump multi-scale ladder.
3. **A5** `MC_Maze_Small` v0.2 held-out protocol and result.

### Phase 4 — External validation (days 121–180+)

1. **A6** Independent replication kit and author-handoff exercise.
2. Write the first E3/E4-ready communication package from the exact receipts.
3. **C1/C2** OFS release-line decision and runtime promotion only if governance allows.
4. **D3** Neural Atlas product proof from real evidence.

Dependency graph:

```text
A1 (G5 consumer contract) ───────────────┐
A2 (NG-2d MFKAN decision) ───────────────┼─> A6 (replication kit)
B2 (S3 reliability) ──────┐              │
B1 (SOA basis-credit) ────┼──────────────┼─> M1 evidence loop
D1/D2 (OFS→IC bridge) ────┘              │
A3 (PH + Hellinger) ───────┐             │
A4 (capacity ladder) ──────┼─────────────┘
A5 (MC_Maze v0.2) ─────────┘
E1/E2/E3/E4 ─────────────── continuous governance spine
```

## 6. Prospectus

### 6.1 Problem

Modern interpretability and monitoring tools expose a model through many observer
frames: probes, sparse dictionaries, low-dimensional projections, attention maps,
behavior metrics, dashboards, and steering vectors. A frame can be locally intuitive
while distorting the geometry that matters. There is no standard, auditable way to know
when a frame preserves the system's intrinsic metric, topology, density, and admissible
navigation paths well enough to support explanation, monitoring, guardrails, or control.

### 6.2 Thesis

**Structural Neural Observability (SNO)** makes observer-frame fidelity itself the
measurable object. Instead of asking only whether a representation contains structure, it
asks whether the declared frame preserves that structure, where it distorts it, and
whether those measurements survive negative controls and cross-domain transfer.

The stack implements that thesis as a governed evidence pipeline:

- `structural-observability` / `structural-observability-algorithms` define the observer
  frame and shadow records;
- `neural-geometry` computes SNO metrics, tomographic geometry, persistent homology,
  behavior alignment, and calibrated surrogate observers;
- `systems-resonance` owns preregistration, exact-roster scientific packages, and
  fail-closed evidence gates;
- `distributed-knowledge-mesh` and `orion-cartography-suite` supply edge/surrogate/inversion
  runtimes and parity benchmarks;
- `observer-frame-system` and `ofs-runtime` supply the contract kernel and governed
  runtime boundary;
- `neural-stratum` bridges routing/field exports;
- `invariantcomputer` presents sealed metadata-only evidence under `VIEW_ONLY` and
  `NO_AUTHORITY`.

### 6.3 What becomes valuable at M1

At M1, a researcher or operator can produce a preregistered question, observe a model or
system under a declared frame, see the exact partial-observability/shadow and surrogate
diagnostics, seal the metadata-only receipt through OFS, inspect it in InvariantComputer,
and hand an independent author a package that reproduces the verdict without access to
private producer state. The system becomes **auditable research infrastructure** rather
than a collection of local scripts.

### 6.4 Primary audiences

1. **AI safety and evaluation teams** that need to know whether an interpretability or
   monitoring frame is preserving the structure it claims to represent.
2. **Complex operations and cyber-physical teams** that need partial-observability,
   shadow-gap, and structural-credit diagnostics for distributed systems.
3. **Research collaborators and reviewers** who need reproducible packages with explicit
   claim ceilings and preserved negatives.
4. **Product teams** building read-only evidence workspaces (InvariantComputer /
   Neural Atlas) that must never silently convert observations into authority.

### 6.5 Differentiation

- Not just a causal-chain interpretability program: the primary target is safe
  navigational awareness under observer-frame distortion.
- Not an unconstrained surrogate: every surrogate model is compared with calibrated simple
  baselines and explicit MLP controls under grouped splits.
- Not a dashboard-only product: every visible claim is bound to a schema, digest, evidence
  class, negative control, and authority ceiling.
- Not a single-model experiment: the same observer-frame language is intended to cross
  language models, biological neural data, and operational telemetry.

### 6.6 Success metrics

| Metric family | M1 target |
| --- | --- |
| Scientific evidence | At least one E3 result; one preserved E2 exact-roster result; one retained negative or blocked result with full evidence |
| Frame-fidelity validity | `PSE_v1`/`PS_v1` and topology metrics implemented with formal-v1 fixtures; persistent homology replaces threshold proxy where claimed |
| Cross-model generalization | Capacity-jump ladder across at least four scales with controls |
| Cross-domain transfer | `MC_Maze_Small` v0.2 held-out protocol evaluated with controls |
| Reproducibility | Clean-checkout validation matrix passes; out-of-Git artifacts hashed and referenced by ID |
| Governance | Zero undocumented executable surfaces; no raw payloads/secrets in Git; all remote `main` heads clean and pinned |
| Integration | One OFS-sealed bundle imported read-only by InvariantComputer with tamper/digest tests |
| Replication readiness | Independent author kit consumed in a disconnected dry-run |

### 6.7 Non-goals and claim ceilings

M1 explicitly does **not** claim:

- general system resonance or a resonance episode;
- production steering or a live model-control loop;
- medical, clinical, biological, safety, regulatory, or financial validation;
- scaling/allometry beyond tested scales;
- that MFKAN or B-spline basis credit explains a model's internal mechanism;
- that any local or synthetic result is E3/E4 without the exact protocol and replication.

## 7. Risks and mitigations

| Risk | Consequence | Mitigation |
| --- | --- | --- |
| Evidence inflation | Small exact-roster result presented as general mechanism or product readiness | Every report names evidence stage and non-claims; gates unchanged; negative results retained |
| Prompt/group leakage | Contaminated training/calibration/evaluation | Prompt-text SHA-256 firewall; grouped LOMO/LOFO; sealed replication sets |
| Surrogate overclaim | MFKAN basis credit mistaken for model-neuron interpretability | Keep basis-credit diagnostics labeled surrogate-only; no basis-credit contribution to claim gates |
| Small-sample calibration failure | Nested Platt/isotonic degrades grouped metrics | Preserve negative result; require Z3 support or preregistered small-support method |
| Cross-repo drift | OFS pins, runtime selection, or KAN-JSON copies diverge | Pin ledger, drift check, shared-core parity tests, release-tool-only version changes |
| G5 authorization leak | Model/cache access before protocol, preflight, and owner authorization | Producer tests use fake runtime only; consumer protocol must fail closed before model access |
| Raw payload leakage | Weights/activations/prompts enter Git or logs | Outside-Git lab root, pre-completion scans, validator rejection markers |
| Product overreach | Read-only evidence interpreted as action authority | `NO_AUTHORITY`, `VIEW_ONLY`, `Act: DISABLED`, no action route without separate contract |

## 8. Immediate next actions after this plan

1. Commit ADE-STE-001, ADE-STE-002, and the current docs index updates in `neural-geometry`.
2. Refresh `observer-frame-system` adapter pins to `neural-geometry` `83be785` and rerun
   `make check`.
3. Implement **Slice A1**: G5 v0.4 independent consumer protocol, preflight, and package
   validator in `systems-resonance`; do not execute.
4. Implement **Slice A2**: NG-2d decision run; preserve the gate.
5. Implement **Slice B2**: Wave S3 reliability instrumentation propagation.
6. Prove **Slice D1**: Neural Stratum → OFS L3 → InvariantComputer end-to-end read-only
   import with digest/tamper tests.
