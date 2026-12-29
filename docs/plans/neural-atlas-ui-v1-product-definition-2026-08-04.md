# Neural Atlas UI v1 Product Definition

Date: 2026-08-04

Decision: `PROPOSED_INTERNAL_READ_ONLY_INSTRUMENT_V1`

Evidence class: product and interface planning; no research execution, metric
recomputation, scientific claim upgrade, or production-control authority

## Goal

Define what Horizon Geometry Lab, Neural Atlas, and the first Neural Geometry
and Neural Tomography instruments should look like, which user questions each
instrument answers, and which functions belong in a coherent v1.

The plan turns the current metadata dashboard, frozen read-model contracts,
tomology artifacts, aggregate evidence packages, and OSTER synthetic records
into one reviewable product boundary before frontend implementation begins.

## Boundary

This document defines:

- the product hierarchy and vocabulary;
- primary users and workflows;
- application information architecture;
- low-fidelity screen composition;
- instrument responsibilities;
- v1 inclusion and exclusion decisions;
- read-model and evidence-traceability requirements;
- interaction, visual, accessibility, and validation requirements; and
- an implementation sequence.

This document does not implement a frontend, change a research protocol, read
raw payloads, authorize an experiment, choose a research threshold, or change
the outcome of an existing gate.

The authoritative research sequence remains
[`project-assessment-and-next-stage-validation-trajectory-2026-07-13.md`](project-assessment-and-next-stage-validation-trajectory-2026-07-13.md).
The immediate UI evidence boundary remains
[`stage2g-model-entry-and-visualization-readiness-contract-2026-08-02.md`](stage2g-model-entry-and-visualization-readiness-contract-2026-08-02.md).

## Non-goals

- No raw prompt, activation, logit, hidden-state, tensor, distance-matrix,
  metric-array, top-token, model-output, W&B-internal, or model-weight viewer.
- No model loading, inference, benchmark execution, support generation, retry,
  threshold fitting, winner selection, or scientific metric recomputation.
- No production steering, control recommendation, automated mitigation, or
  safety certification.
- No authoritative 3D manifold scene unsupported by a validated coordinate
  and uncertainty read model.
- No single geometry-quality score that hides failed components or missing
  evidence.
- No hosted multi-user platform, billing, collaboration, notification, or
  external API in v1.
- No Agent Observatory, Scientific Atlas, Structural SLO automation, quantum
  forecasting, or Decision Path Simulator in v1.
- No public-facing or customer-certified language in v1.

The no-hosted-platform boundary does not exclude a separately authorized,
protected static preview used only for hosted-behavior and independent
accessibility review. Such a preview adds no multi-user product capability,
research execution, production promotion, or public-release authority.

## Assumptions

- The first users are internal researchers, ML engineers, and reviewers.
- v1 is a local-first desktop web application optimized for a research
  workstation rather than a mobile consumer product.
- The UI consumes immutable, versioned, validated read models and never treats
  its own rendering as evidence.
- Existing static dashboard output remains a compatibility and rollback
  surface while the richer interface is developed.
- The initial visual corpus can use preserved synthetic pass, fail, abstain,
  blocked, missing, and no-authority artifacts already represented in the repo.
- Every visual mark can be traced to an artifact identity and declared observer
  frame, or it must not render.

## Evidence class

This is a proposed product-definition artifact. It uses implemented schemas and
validated metadata surfaces to bound the design, but it does not establish that
the described UI exists or that any rendered geometry is scientifically valid.

## Validation path

For this planning artifact:

1. Read the changed files for link, vocabulary, and claim consistency.
2. Confirm that v1 never gains research execution or metric authority.
3. Scan for placeholder-marker drift.
4. Scan for credentials, secrets, generated dumps, and private customer data.
5. Run the repository documentation validation path, distinguishing any
   pre-existing worktree failure from a regression caused by this document.

Future implementation requires automated read-model fixtures, component tests,
accessibility checks, a production build, and browser-based visual QA.

## Risks and rollback

| Risk | Control | Rollback |
| --- | --- | --- |
| Visual polish makes diagnostic data feel authoritative | Keep evidence class, claim boundary, gate state, and observer frame persistent | Fall back to the existing metadata-only dashboard |
| A rich Atlas becomes a decorative manifold viewer | Render only marks backed by versioned aggregate or geometry-display contracts | Disable the unsupported view and retain tabular/layer-profile evidence |
| Failures disappear behind summary states | Treat fail, abstain, blocked, missing, and invalid as first-class independent states | Reject the build in fixture and visual QA |
| UI code begins recomputing research metrics | Require a renderer-only read-model boundary and test that no research package is imported | Remove the computation path and consume the validated source artifact |
| Raw artifacts leak into the product bundle | Use explicit allowlists, schema adapters, safety scans, and outside-Git source packages | Delete the bundle, rotate any exposed secret, and block release |
| The product architecture grows faster than the evidence | Keep v1 local, read-only, and fixture-driven | Stop at the evidence explorer and defer Atlas expansion |

## Product decision

The recommended product hierarchy is:

```text
Horizon Geometry Lab                 product and workspace shell
└── Neural Atlas                     first model-internals workspace
    ├── Overview                     evidence and run orientation
    ├── Frames                       observer-frame comparison instruments
    ├── Atlas                        layer, family, and candidate-structure views
    ├── Shadows                      distortion, coverage, and disagreement views
    ├── Tomography                   partial-observation and tomology instruments
    ├── Reconstruction               candidate and acquisition playback
    └── Evidence                     lineage, gates, failures, and exports
```

Neural Atlas should feel like a scientific mission-control console: dense,
quiet, inspectable, and designed for repeated comparative work. It should not
look like a generic AI dashboard or a cinematic brain visualization.

### Visual north star

The Atlas must be visually revolutionary because it makes the epistemic shape
of the work perceptible, not because it decorates uncertain evidence. Its
signature visual is an instrument field: source-bound marks arranged into
supported, fractured, authority-boundary, and unresolved strata; provenance
threads converging on an explicit observer aperture; and lenses that alter
emphasis without altering data or concealing negative results. Motion is slow,
cosmetic, and removable. Color, shape, labels, and table equivalents carry the
state redundantly. Every mark opens the same evidence inspector used by the
rest of the product.

The visual system has three hard boundaries. Presentation coordinates are
deterministic renderer layout, never claimed latent coordinates. Proximity is
not semantic distance. Animation is not measurement. Future native geometry
may replace the presentation field only after a versioned read model can bind
every coordinate, uncertainty region, observer frame, and source artifact.

The first product promise is deliberately narrow:

> Compare what different observer frames can and cannot support, inspect where
> their views distort or become uncertain, and trace every conclusion back to
> its evidence and failure boundary.

## Governing UI invariants

1. No geometry, chart, score, report, or path renders without an observer frame.
2. Artifact validity, gate outcome, evidence maturity, and execution authority
   remain separate dimensions.
3. Missing evidence is not neutral and never inherits a successful color.
4. Pass means a declared gate passed; it does not mean scientific truth,
   production readiness, or intervention safety.
5. Abstention is a successful bounded behavior when the contract expects it.
6. Failure records are preserved, filterable, and at least as visible as passes.
7. Primary and replication evidence are never pooled in the UI.
8. The UI may filter, sort, compare, annotate locally, and export a view; it may
   not fit, tune, select, generate support, or execute research.
9. Every visible value exposes artifact ID, digest, schema, evidence class,
   claim classification, frame, split role, and validation state on inspection.
10. Visual coordinates are observer outputs, not latent ground truth.

## Users and jobs

### Research scientist

Primary jobs:

- compare the same family under multiple observer frames;
- inspect whether preserving and destructive controls separate as expected;
- find layers with stable or changing structural signatures;
- distinguish observed, derived, inferred, and forecast structure;
- inspect uncertainty, missingness, and residuals before writing a claim; and
- assemble a reproducible evidence view for review.

### ML or research engineer

Primary jobs:

- verify model, revision, run, layer, token, prompt-family, and split bindings;
- identify missing artifacts and stopped gates;
- review model-ladder and machine-readiness metadata;
- compare aggregate outputs without opening raw payloads; and
- validate that a report bundle is complete and correctly classified.

### Independent reviewer or governance owner

Primary jobs:

- follow the lineage from protocol to rendered statement;
- audit whether a negative result remains visible;
- distinguish a valid package from a passing gate;
- inspect non-claims, limitations, and no-retry boundaries; and
- export a stable review snapshot without depending on the interactive UI.

### Later users, outside v1

- agent-platform operator;
- scientific-AI domain researcher;
- customer model-risk reviewer; and
- production observability or safety operator.

These later roles require additional domain contracts, security boundaries,
and evidence before their workflows should influence v1.

## Core state model

The UI must show four independent state axes instead of collapsing them into a
single badge.

| Axis | Example values | Meaning |
| --- | --- | --- |
| Artifact validity | `VALID`, `INVALID`, `UNVALIDATED` | Whether the package satisfies its software contract |
| Gate outcome | `PASS`, `FAIL`, `ABSTAIN`, `BLOCKED`, `MISSING`, `NOT_RUN` | What happened under the declared decision rule |
| Evidence maturity | `CONTRACT`, `SYNTHETIC_DIAGNOSTIC`, `EXPLORATORY_MODEL`, `PRIMARY`, `REPLICATION` | What evidence class the result occupies |
| Authority | `VIEW_ONLY`, `EXECUTION_BLOCKED`, `SEPARATE_AUTHORIZATION_REQUIRED` | What the artifact allows an operator to do |

A package can therefore be `VALID + FAIL + SYNTHETIC_DIAGNOSTIC +
EXECUTION_BLOCKED`. That is a correct, informative product state—not an error
screen.

## Information architecture

### Global shell

Persistent application regions:

- **Context bar:** workspace, subject/model, revision, pinned evidence package,
  split role, and global validity/outcome/evidence/authority states.
- **Primary navigation:** Overview, Frames, Atlas, Shadows, Tomography,
  Reconstruction, Evidence.
- **Instrument bar:** family, layer or range, token/time, metric, projection,
  control role, and comparison A/B selectors relevant to the active view.
- **Main canvas:** the active instrument.
- **Evidence inspector:** a persistent right rail for the selected mark or row.
- **Status rail:** blockers, failed gates, missing artifacts, and current view
  limitations.

Recommended desktop frame:

```text
┌ Context: Neural Atlas / package / split / VALID / FAIL / VIEW ONLY ─────────┐
├──────────────┬────────────────────────────────────────────┬─────────────────┤
│ Overview     │ Instrument bar: family layer frame metric │ Evidence        │
│ Frames       ├────────────────────────────────────────────┤ inspector       │
│ Atlas        │                                            │                 │
│ Shadows      │ Main scientific canvas                     │ artifact ID     │
│ Tomography   │                                            │ digest          │
│ Reconstruction                                            │ frame           │
│ Evidence     │                                            │ uncertainty     │
│              │                                            │ limitations     │
├──────────────┴────────────────────────────────────────────┴─────────────────┤
│ Status rail: blockers · failures · missing evidence · no-authority notice   │
└─────────────────────────────────────────────────────────────────────────────┘
```

The right inspector should remain open on wide screens. On narrower screens it
becomes a drawer. v1 should target 1280-pixel and wider research workstations,
remain usable at 1024 pixels, and provide review/export rather than full
instrument interaction on phones.

### Workspace selection

The opening action is to select or load a **review workspace manifest**, not to
open an automatically inferred latest run. The manifest pins the allowed
artifact set and their digests. Recent workspaces may be listed, but the UI must
not silently replace a pinned package with a newer one.

## Neural Atlas v1 screens

### 1. Overview — Evidence cockpit

User question:

> What evidence package am I looking at, what happened, and what is blocked?

Primary elements:

- four-axis state banner;
- evidence-lineage ribbon from protocol to UI read model;
- gate matrix with failed and missing rows expanded by default;
- model or synthetic-family ladder status;
- failure and abstention ledger;
- artifact-presence and validation summary;
- machine headroom and run-state metadata when supplied; and
- explicit non-claims.

V1 interactions:

- select a lineage node to inspect its IDs and bindings;
- filter gates by status, family, frame, endpoint, or split;
- jump from a blocker to the relevant instrument cell;
- copy an artifact ID or digest; and
- export the current evidence view.

The Overview is the default landing screen because it prevents the visual map
from outrunning the evidence.

### 2. Frames — Frame Explorer

User question:

> How does the same object look under two declared observer frames?

Primary elements:

- A/B frame selectors;
- a full frame declaration for each side;
- preserving/destructive/control role labels;
- endpoint comparison rows for `PS_v1`, `PSE_v1`, `LGD_v1`, topology decision,
  coverage, and stability when present;
- separate point estimate and interval glyphs;
- decision and failed-support markers;
- frame-difference explanation based only on declared metadata; and
- controls pinned adjacent to the frame they challenge.

V1 visualization:

- aligned small multiples and interval plots;
- a layer-by-endpoint comparison table;
- no auto-ranked winner;
- no default composite `SO_v1` authority score; and
- `SO_v1` may appear only as an audit-only component view when every bound
  component is valid.

Low-fidelity composition:

```text
┌ Frame A: identity ───────────────┬ Frame B: gaussian projection ────────────┐
│ layer  metric  estimate  95% CI │ layer  metric  estimate  95% CI          │
│  02    PS      ├────●───┤ PASS  │  02    PS       ├──●────┤ ORDERING       │
│  02    LGD     ├──●─────┤ PASS  │  02    LGD      ├────●──┤ ORDERING       │
├─────────────────────────────────┴──────────────────────────────────────────┤
│ Controls: permutation PRESERVE · rewiring REJECT · OOD ABSTAIN             │
│ Selected cell lineage and limitations → Evidence inspector                 │
└─────────────────────────────────────────────────────────────────────────────┘
```

### 3. Atlas — Structural Atlas

User question:

> Which candidate structures appear across layers and families, and how stable
> or ambiguous are those annotations?

The v1 Atlas is not a free-form point cloud. It is a set of faithful aggregate
views over the available tomology and metric read models.

Primary elements:

- layer × concept-family matrix;
- dominant tested frame and contribution-share composition;
- layer emergence profile;
- best-supported layer as a declared diagnostic annotation, not a winner;
- local-order and topology decisions shown separately;
- ambiguity, residual, and unknown markers; and
- direct links to pattern, transition, and OSTR entries.

V1 visual forms:

- matrix cells;
- stacked contribution bars;
- layer-profile traces;
- compact structural glyphs for declared candidate classes; and
- uncertainty or missingness overlays.

V1 explicitly excludes:

- invented embedding coordinates;
- 3D globe, brain, galaxy, or landscape metaphors;
- raw activation scatterplots;
- topology labels supported only by a projection; and
- labels that force an OSTR residual into the nearest known class.

### 4. Shadows — Shadow Map

User question:

> Where does this frame lose distance, local order, topology, coverage, or
> stability?

Primary elements:

- layer × family × endpoint distortion matrix;
- preserving versus destructive control overlay;
- point estimates and intervals;
- coverage and missingness texture;
- separate topology-decision lane;
- frame-disagreement lane; and
- detail inspector for source support and limitations.

The default map should use a neutral sequential scale for metric magnitude and
independent status borders or patterns. It must not use a green-to-red gradient
that conflates numeric direction with decision state.

Each cell must distinguish:

- measured and valid;
- measured and failed;
- expected abstention;
- missing;
- invalid package;
- not applicable; and
- blocked before measurement.

V1 Shadow Map data remains aggregate. A future local-field shadow view requires
a separate validated local-coordinate, privacy, uncertainty, and rendering
contract.

### 5. Tomography — Tomology Workbench

User question:

> What partial observations, patterns, transitions, seams, and unresolved
> structures have been registered?

Primary subviews:

#### Layer profile

- structural signature by layer;
- first-to-last change summary;
- best layer by tested frame contribution;
- residual share and cross-validated fit; and
- observer-frame and prompt-family bindings.

#### Pattern catalog

- known pattern IDs and compatibility labels;
- frequency by model, family, layer, and metric;
- evidence and claim class;
- ambiguity count; and
- linked source atlas rows.

#### Transition map

- observed pattern transitions across adjacent layers;
- transition counts and compatibility status;
- a matrix or alluvial-style view only when every edge is directly backed by
  the transition read model; and
- no causal language.

#### Open registry

- OSTR residual and novelty entries;
- nearest tested signatures, when the artifact supplies them;
- residual magnitude or declared novelty evidence;
- review state: open, explained by known artifact, still ambiguous, or retired;
  and
- no forced closed-set classification.

The Tomology Workbench should use “observed pattern,” “compatible with,”
“ambiguous,” and “residual” language. It should avoid “discovered mechanism” or
“true topology.”

### 6. Reconstruction — Synthetic Reconstruction Explorer

User question:

> Given partial geographies, which candidate reconstructions remain plausible,
> and what observation would reduce uncertainty next?

V1 is synthetic-only and playback-only.

Primary elements:

- observation and partial-geography coverage summary;
- candidate geometry ranking with posterior or diagnostic score;
- held-out validation metrics;
- failure modes and ambiguity margin;
- observed, held-out, and masked status without rendering prohibited raw
  payloads;
- one-step active acquisition choice;
- expected versus actual entropy reduction; and
- active-choice versus named random-control comparison.

Low-fidelity composition:

```text
┌ Partial geography ─────────────┬ Candidate set ─────────────────────────────┐
│ coverage          0.62         │ 1 cycle + two branches   0.44              │
│ missing patches   3            │ 2 pure cycle             0.31              │
│ uncertainty       declared     │ 3 tree                   0.17              │
├───────────────────────────────┴─────────────────────────────────────────────┤
│ Acquisition playback: selected action Q-017 · expected ΔH · actual ΔH       │
│ Control: mean available action outcome · result: diagnostic only            │
├─────────────────────────────────────────────────────────────────────────────┤
│ Candidate geometry = inferred synthetic structure, never latent truth       │
└─────────────────────────────────────────────────────────────────────────────┘
```

V1 must preserve the current limitation that the active-tomography control is
the mean outcome across the enumerated action set, not an independent random
policy experiment.

### 7. Evidence — Lineage and report workspace

User question:

> Can I reproduce why this mark, decision, or limitation appears?

Primary elements:

- protocol → generator/spec → plan → run/lock → report → read-model lineage;
- canonical digest and file-manifest verification;
- schema and validator status;
- split-role separation;
- gate and blocker list;
- evidence and claim class;
- uncertainty contract;
- raw-payload exclusion state;
- limitations and non-claims; and
- exportable review manifest.

V1 export formats:

- stable review JSON containing IDs, digests, selected filters, and visible
  source fields;
- printable HTML view; and
- Markdown evidence summary.

Exports must never embed raw source payloads or convert the current screen into
a stronger claim.

## Shared instruments

### Evidence inspector

Selecting any mark, row, cell, transition, or candidate opens the same
inspector contract:

- human label and exact field name;
- rendered value and unit;
- directionality and decision semantics;
- point estimate and interval, when present;
- artifact ID, schema version, and canonical digest;
- source artifact location or safe reference;
- evidence class and claim classification;
- observer frame;
- split role and cluster unit;
- validation state;
- blockers, failed controls, and missing fields;
- limitations; and
- “what this does not establish.”

### Gate matrix

The gate matrix is a shared component used by Overview, Frames, Shadows, and
Evidence. Rows are gates or firewalls; columns are family, frame, endpoint, or
split depending on context. Missing and blocked cells are rendered explicitly.
Failures sort first by default, while the original preregistered order remains
available.

### Evidence-lineage ribbon

The ribbon is not a generic progress stepper. Every node is an immutable
artifact or declared absence. Node state includes validity and gate outcome.
The renderer must allow a valid failure package and must show prohibited jumps,
such as calibration failure directly to model execution.

### Frame declaration

Every scientific view keeps a compact, expandable frame strip visible:

```text
system · layer/state · token/time · distribution · projection · metric
sampling/density · intervention family · frame ID · frame digest
```

If required fields are absent, the scientific view is blocked and the missing
frame contract is the main content.

## V1 feature boundary

### Included in v1

| Capability | V1 behavior | Authority |
| --- | --- | --- |
| Workspace manifest loader | Load a pinned local metadata-only review bundle | Read-only |
| Evidence cockpit | Show lineage, gates, blockers, failure/abstention ledger, model ladder | Read-only |
| Frame Explorer | Compare two declared frames and their aggregate endpoints | Read-only |
| Atlas matrix and layer profile | Render tomology atlas rows, profiles, shares, and residuals | Diagnostic read-only |
| Aggregate Shadow Map | Render metric/topology/coverage cells from validated aggregates | Diagnostic read-only |
| Tomology Workbench | Browse patterns, transitions, ambiguity, and OSTR residuals | Diagnostic read-only |
| Synthetic Reconstruction Explorer | Inspect OSTER candidates and held-out diagnostics | Synthetic playback only |
| Active tomography playback | Inspect one-step selected action and named control | Synthetic playback only |
| Persistent evidence inspector | Trace every visible value to its source contract | Read-only |
| View-state export | Export metadata-only JSON, printable HTML, and Markdown summary | Local write only |
| Deep-linkable local state | Preserve workspace, filters, selected artifact, and view | Read-only |

### Explicitly excluded from v1

| Capability | Reason for exclusion | Earliest reconsideration |
| --- | --- | --- |
| Launch or retry experiment | UI cannot be an execution authority | Separate governed operator-console contract |
| Edit thresholds or adapters | Would create post hoc research tuning | New preregistered research version |
| Auto-select “best” frame | Converts comparison into hidden research selection | Validated selection policy and explicit authority |
| Raw activation or prompt viewer | Violates current metadata-only/privacy boundary | Separate secure artifact product and access model |
| Free-form 2D/3D manifold explorer | No validated coordinate/rendering contract | Stable coordinate, uncertainty, and traceability schema |
| Decision Path Simulator | Navigation evidence and safety gates are not ready | Later Stage 7+ product proof |
| Structural SLO alerts | Thresholds are not product-authoritative | Repeated benchmark evidence and operational contract |
| Production steering or mitigation | Explicitly unsafe and unsupported | Separate safety and control program |
| Hosted collaboration | Requires identity, tenancy, storage, and security design | Post-internal product proof |
| Quantum views | No validated diagnostic utility surface | Simulator-first benchmark with named classical baseline |

## V1 source-artifact map

| UI surface | Current source families | Rendering boundary |
| --- | --- | --- |
| Overview | lab index, project maturity ledger, gate reports, review receipts | IDs, statuses, counts, blockers, safe resource metadata |
| Frames | formal metric reports, Stage 2 aggregate endpoint summaries, observer-frame contracts | Aggregate estimates, intervals, decisions, frame metadata |
| Atlas | tomography atlas, layer profile, decomposition summaries | Scalar rows and declared candidate labels only |
| Shadows | `PS_v1`, `PSE_v1`, `LGD_v1`, topology decisions, coverage and stability fields | Aggregate cells only; no local point fields |
| Tomography | pattern catalog, transition matrix, open tomology registry | Metadata patterns, transitions, ambiguity, residuals |
| Reconstruction | OSTER object records, synthetic reconstruction ladder | Synthetic record summaries and candidate scores |
| Active acquisition | OSTER one-step active tomography report | Playback of declared action and control summary |
| Evidence | protocols, manifests, locks, reports, validation receipts | Safe paths, IDs, digests, schemas, limitations |

## Required v1 fixture set

The interface must be designed and tested against contradictory and negative
states, not only a happy path.

1. A valid passing Stage 2F6 synthetic replication package.
2. A valid passing Stage 2G metric-training lock.
3. A valid failed Stage 2G calibration lock with held-out work blocked.
4. The valid Stage 2G v3 `FAIL_DEVELOPMENT_CHECK` package summarized in
   [`../reviews/stage2g-v3-development-failure-review-2026-08-04.md`](../reviews/stage2g-v3-development-failure-review-2026-08-04.md).
5. A missing-artifact and missing-gate fixture.
6. An invalid or digest-mismatched fixture.
7. An expected out-of-library abstention fixture.
8. Tomology atlas, layer-profile, pattern, transition, and OSTR fixtures.
9. OSTER synthetic reconstruction success and ambiguity/failure fixtures.
10. A blocked model-ladder fixture with no execution authority.

The v3 negative result is a particularly important design fixture: the package
is valid, all 4,224 planned cases completed, topology and edge-fidelity checks
passed, yet the frozen LGD ordering and OOD checks failed and no retry is
authorized. The UI must communicate that combined state without calling the run
broken or hiding the failure behind operational success.

## Read-model contract

### Architecture rule

Research artifacts are adapted once into an immutable UI read model. The
frontend renders that read model and does not import research implementations.

```text
validated source packages
        │
        ▼
allowlisted Python adapters ──► versioned Neural Atlas read-model bundle
                                      │
                                      ▼
                              static local frontend
```

### Proposed top-level envelope

```text
schema_version
workspace_id
created_at
subject_ref
source_manifest
artifact_validity
gate_outcome
evidence_class
claim_classification
authority_state
observer_frames
splits
lineage_nodes
lineage_edges
gate_cells
atlas_views
shadow_views
tomology_views
reconstruction_views
resource_summary
blockers
limitations
raw_payloads_rendered = false
```

### Field-level traceability

Every rendered quantitative or categorical field needs a source binding:

```text
view_id
mark_id
display_field
source_artifact_id
source_artifact_digest
source_schema_version
source_json_pointer
observer_frame_id
split_role
evidence_class
claim_classification
```

The adapter must fail closed if a required source field is missing, has the
wrong type, lacks a source pointer, or conflicts with the pinned manifest.

### Renderer permissions

Allowed:

- select and filter already-present rows;
- change sorting and grouping;
- switch a declared visualization form;
- compute presentation-only values such as pixel positions, ticks, or a
  percentage from an already-declared numerator and denominator; and
- persist local view preferences separately from evidence.

Forbidden:

- recompute `PS_v1`, `PSE_v1`, `LGD_v1`, topology decisions, intervals, gates,
  posteriors, entropy reductions, rankings, or selected parameters;
- impute a missing value;
- pool primary and replication;
- turn an audit-only field into a decision; or
- infer an evidence class from visual appearance.

## Visual direction

### Character

Use an **instrumented field lab / neural observatory** language:

- graphite and blue-black application surfaces;
- warm off-white primary text;
- restrained cyan for selected metadata and active focus;
- amber for review, abstention, partial coverage, or expected uncertainty;
- red for failed gates, invalid packages, and claim blockers;
- cool gray plus crosshatching for missing, not run, or unavailable evidence;
- fine grid and contour motifs only where they support orientation; and
- square or lightly radiused instrument panels rather than oversized soft
  cards.

The interface should feel closer to a scientific workstation, oscilloscope, or
mission console than to an analytics SaaS landing page.

### Status encoding

Color must never be the only status channel. Every state also gets a word,
icon, border treatment, or texture.

| State | Color family | Additional encoding |
| --- | --- | --- |
| Pass | restrained cyan/teal | check plus `PASS` |
| Fail | red | stop icon, solid border, `FAIL` |
| Abstain | amber | open-circle icon, `ABSTAIN` |
| Blocked | red-gray | lock icon, diagonal border |
| Missing | neutral gray | crosshatch, `MISSING` |
| Not run | neutral gray | hollow cell, `NOT RUN` |
| Invalid | magenta-red reserved for contract errors | broken-link icon, `INVALID` |

Artifact validity and gate outcome should never share the exact same visual
badge treatment.

### Typography and density

- Use a highly legible system sans for UI and a system monospace for IDs,
  metrics, digests, and compact tables.
- Use tabular numerals for quantitative comparison.
- Optimize for information density with 28–36 pixel control rows and
  36–44 pixel table rows.
- Keep chart titles factual and short; put method and claim explanations in the
  inspector rather than repeating paragraphs inside the canvas.
- Avoid rounded text pills where a status icon, compact tag, or labeled column
  is clearer.

### Charts

- Prefer aligned small multiples, matrices, interval plots, contribution bars,
  layer traces, and topology glyphs.
- Use identical axes for A/B frame comparisons.
- Show interval level and cluster unit in the inspector and chart subtitle.
- Preserve zero and decision thresholds when the source contract defines them.
- Do not truncate an axis in a way that amplifies small differences without an
  explicit visible break.
- Let users reveal exact values on focus or hover, but keep keyboard access.

## Interaction model

### Selection

One selected mark drives the evidence inspector. Multi-select is limited to
explicit A/B comparisons. Selection never changes the underlying evidence
bundle.

### Filtering

Filters must show the number of hidden failures and missing cells. If a filter
would remove every failure, the UI displays a persistent “failures hidden by
current filter” notice with a one-action reset.

### Sorting

Declared protocol order is the default. Users may sort by value or status, but
the UI records the sort in the exported view state. No screen defaults to a
score-maximizing order that implies an approved winner.

### Comparison

A/B comparison requires the same declared subject and compatible endpoint
units. Incompatible frames may still be displayed side by side, but numeric
deltas remain disabled and the incompatibility is explicit.

### Notes

Local review notes may be added to a view-state export in v1. They remain
separate from source evidence, cannot edit a gate or claim class, and are
labeled as reviewer annotations.

## Accessibility and review ergonomics

- Meet WCAG 2.2 AA contrast for text and essential graphics.
- Provide keyboard navigation across navigation, matrices, and evidence rows.
- Give every chart an equivalent table or structured text view.
- Preserve focus when the evidence inspector updates.
- Do not require hover to access values or provenance.
- Provide a reduced-motion mode; v1 should use little or no animation.
- Ensure pass/fail/abstain/missing remain distinguishable without color.
- Make exported HTML printable in light mode even if the application defaults
  to a dark instrument theme.

## Technical recommendation

### V1 shape

Build a local static single-page application that reads one versioned bundle
and has no server-side execution API.

Recommended repository boundary:

```text
ui/neural-atlas/                 TypeScript UI package
src/neural_geometry/            allowlisted read-model adapters and validators
tests/fixtures/neural_atlas/     small metadata-only UI fixtures
```

Recommended frontend stack for implementation review:

- TypeScript;
- React with Vite for the local static application;
- SVG or Canvas only for views that have an explicit mark contract;
- a small, explicit visualization layer rather than a dashboard template; and
- no remote CDN, font, analytics, or telemetry dependency.

The new Node toolchain is a conscious tradeoff: it adds repository surface area
but provides the interaction, typed component, accessibility, and visual-test
support needed for the Atlas. If minimizing toolchains is preferred, the first
vertical slice may be implemented in the current generated static HTML, but the
read-model contract should be identical so that the renderer can be replaced.

### Security and privacy posture

- Local file or explicit local bundle loading only.
- No arbitrary recursive artifact scan from the browser.
- No outbound network requests in v1.
- Content Security Policy suitable for a static local app.
- Escape all artifact-derived text.
- Read-model validator rejects prohibited raw-payload keys and unsafe paths.
- Export writes only the UI bundle subset plus view state and reviewer notes.

## Delivery sequence

> 2026-08-05 implementation note — Increment 0 and the first Evidence Cockpit
> vertical slice now have a Python/static-HTML implementation in
> `src/neural_geometry/neural_atlas_ui.py`, a versioned product contract in
> `protocols/product_contracts/neural_atlas_ui_read_model_v1.json`, a complete
> state-gallery fixture, and focused tests in `tests/test_neural_atlas_ui.py`.
> The implementation preserves the valid Stage 2G v3 failure, its no-retry and
> execution-blocked state, field-level source bindings, raw-payload exclusion,
> and zero-recomputation renderer boundary. It does not complete Frames,
> Shadows, Atlas, Tomology, Reconstruction, or hosted/runtime product work.

> 2026-08-07 workspace-loader note — Increment 1 now includes a frozen
> `sno.neural_atlas_workspace_manifest.v1` contract and a fail-closed loader.
> Generated packages contain exactly the manifest plus the three declared
> Evidence Cockpit files. Loading rejects undeclared files, unsafe paths,
> symlinks, digest drift, stale validation receipts, workspace-identity drift,
> raw-payload declarations, and any execution or scientific authority. The
> loader reads only the three allowlisted files and performs no recursive
> artifact discovery or research recomputation. View-state export remains a
> separate incomplete Increment 1 deliverable.

> 2026-08-07 view-state-export note — Increment 1 is now complete in the
> static/Python product slice. The frozen `sno.neural_atlas_view_state.v1`
> contract records workspace and manifest-contract identity, protocol-order
> sort, current filter, selected source binding, observer-frame identity,
> visible bindings, and explicit hidden-failure and hidden-missing counts.
> Reviewer annotations are separately classified as commentary rather than
> source evidence. The cockpit provides offline JSON, printable HTML, and
> Markdown controls, while the Python writer emits an exact four-file review
> package with deterministic state identity and round-trip validation.
> Tampering, extra files, symlinks, raw-payload fields, authority changes,
> claim upgrades, and stale receipts fail closed. Frames and aggregate Shadows
> remain the next separate increment.

> 2026-08-07 Frame-and-Shadow note — Increment 2 is now implemented as a
> separate additive static/Python instrument bundle so the frozen Increment 1
> workspace remains backward-compatible. The versioned
> `sno.neural_atlas_frame_shadow_read_model.v1` contract carries three declared
> observer frames, compatible and incompatible A/B pair contracts,
> precomputed metric intervals, preserving/destructive/control roles, explicit
> missing, blocked, abstention, invalid, and not-applicable cell semantics,
> field-level source bindings, and a categorical topology lane separate from
> local-order and other numeric endpoints. The renderer provides A/B selectors,
> aligned interval views, the aggregate Shadow Map, evidence inspection, and
> table equivalents for every visual. The exact outside-Git package loader
> rejects undeclared files, symlinks, digest drift, stale receipts, raw-payload
> keys, metric-value imputation, comparison incompatibility drift,
> primary/replication pooling, winner authority, and research recomputation.
> The bundle is a deterministic interface fixture and does not establish a
> measurement, geometry, topology, or model claim.

> 2026-08-07 Atlas-and-Tomology note — Increment 3 is now implemented as a
> separate additive static/Python instrument bundle. The versioned
> `sno.neural_atlas_atlas_tomology_read_model.v1` contract carries a complete
> layer-by-family aggregate matrix, declared structural glyphs, contribution
> shares, emergence annotations, patterns, directly backed adjacent-layer
> transitions, and open OSTR review entries. Every rendered mark has an
> immutable fixture digest, JSON pointer, observer frame, split role, evidence
> class, claim class, and rendered-field binding. Unknown support, ambiguity,
> failed controls, insufficient evidence, open residuals, and retired audit
> entries remain reviewer-visible. The renderer provides Structural Atlas and
> Tomology Workbench instruments plus table equivalents; the exact four-file
> outside-Git loader rejects raw fields, invented coordinates, malformed
> intervals or shares, incomplete matrix coverage, source drift, extra files,
> symlinks, digest tampering, and stale receipts. The deterministic fixture is
> interface-contract evidence only and does not establish a structure,
> mechanism, causal transition, topology, model, or scientific claim.

> 2026-08-07 Reconstruction-playback note — Increment 4 is now implemented as
> a separate additive static/Python instrument bundle. The versioned
> `sno.neural_atlas_reconstruction_playback_read_model.v1` contract carries
> aggregate partial-geography coverage, precomputed inferred-candidate ranks
> and ambiguity, held-out fixture diagnostics, a recorded one-step entropy
> playback, the named mean-enumerated-action control, and next-observation
> annotations. Every rendered mark has an immutable fixture digest, JSON
> pointer, observer frame, synthetic-playback split role, evidence class,
> claim class, and rendered-field binding. A control-underperforming case and
> an insufficient-evidence case are the default and required negative states;
> neither permits score, metric, action, or control-value imputation. The
> renderer provides complete table equivalents and no run or acquisition
> control. The exact four-file outside-Git loader rejects raw geography,
> coordinate, activation, or model payloads; candidate-truth upgrades;
> probability, entropy, coverage, and control-consistency drift; extra files;
> symlinks; digest tampering; and stale receipts. The deterministic fixture is
> interface-contract evidence only and does not establish reconstruction,
> latent geometry, topology recovery, model behavior, or control validity.

> 2026-08-07 Visual-alpha note — The Evidence Cockpit now includes the first
> source-bound Atlas Field as an additive instrument. Its deterministic scene
> contract maps every gate exactly once into supported, fracture,
> authority-boundary, or unresolved strata and binds each interactive mark to
> the existing evidence inspector. Structure, Fracture, and Provenance lenses
> change emphasis only; they do not hide states, recompute research values, or
> add execution authority. The field uses presentation coordinates only and
> explicitly makes no latent-position or semantic-distance claim. This visual
> alpha establishes the Atlas visual language; it does not replace the
> separately packaged Increment 3 Structural Atlas and Tomology Workbench.

> 2026-08-07 Visual-beta note — Increment 2 now carries Observer Parallax as
> its signature comparison field. Each declared A/B frame receives its own
> observer plane and axis-normalized endpoint positions; identity rays bind the
> two marks for the same endpoint without computing a delta or implying a
> shared scale. Missing, blocked, abstaining, and not-applicable cells remain
> nonnumeric marks. Every node resolves through the existing evidence
> inspector, and incompatible-unit comparisons retain the same explicit
> boundary. This is observer-relative presentation, not recovered latent
> geometry, automatic ranking, or research recomputation.

> 2026-08-07 product-proof note — Increment 5 now has an executable static
> review in `src/neural_geometry/neural_atlas_product_proof.py` and a frozen
> contract in `protocols/product_contracts/neural_atlas_product_proof_v1.json`.
> It regenerates and validates the four shipped instrument surfaces, freezes
> their HTML snapshot digests, audits the complete state gallery, static
> accessibility contract, CSP/offline boundary, deterministic byte budgets,
> scientific traceability, claim language, and outside-Git packaging/launch
> instructions. Eight audit classes pass. The safe fixture gallery now renders
> `INVALID` artifact validity explicitly, and Frame/Parallax uses one live,
> source-bound presentation field across all declared comparisons rather than
> three repeated SVGs. Its 97,854-byte surface and the 325,122-byte four-surface
> total pass the unchanged 100,000-byte and 350,000-byte budgets. The report
> still intentionally returns `NO_GO_BROADER_IMPLEMENTATION` because the seven
> primary screens do not yet operate from one versioned bundle with consolidated
> navigation.
> Static accessibility checks are not assistive-technology certification, and
> byte budgets are not hosted-runtime telemetry. The next product slice is the
> consolidated seven-screen single-bundle workspace; no live execution,
> scientific authority, hosted release, or product acceptance is granted.

> 2026-08-07 consolidated-bundle note — Increment 6 closes the final static V1
> acceptance blocker with `sno.neural_atlas_bundle.v1`. One exact seven-file
> outside-Git package now carries a consolidated Overview shell and seven local
> routes into the unchanged Evidence Cockpit, Frame/Shadow, Atlas/Tomology, and
> Reconstruction surfaces. Hash routing activates both multi-instrument views;
> every page retains the shared seven-screen navigation, static CSP, offline
> boundary, field-level provenance, visible failure and uncertainty states, and
> `VIEW_ONLY` authority. Embedded paired-instrument controls now update the
> canonical hash route so the shell and visible instrument cannot drift. The
> five HTML documents total 363,629 bytes under the
> frozen 375,000-byte bundle budget. All nine static product-proof audits now
> pass and the report returns `GO_BROADER_IMPLEMENTATION` as a product
> recommendation. `product_acceptance_ready: true` means the frozen local static
> V1 criteria are satisfied; it is not scientific, execution, assistive-
> technology-certification, hosted-release, or production authority.

#### 2026-08-07 accessibility and responsive hardening slice

- Goal: make the canonical seven-screen static bundle operable and legible
  across keyboard navigation and 390, 1024, and 1280 pixel review widths.
- Boundary: bundle chrome and routing only; the four frozen source surfaces,
  fixtures, evidence values, observer frames, and claim states remain unchanged.
- Non-goals: assistive-technology certification, hosted performance telemetry,
  release authorization, live acquisition, evidence recomputation, and control.
- Assumptions: the source surfaces keep one semantic `main` landmark and their
  existing metadata-only, offline, `VIEW_ONLY` contracts.
- Evidence class: deterministic interface-contract tests plus local browser
  inspection; this is product implementation evidence, not scientific evidence.
- Validation path: exact regeneration and tamper tests, the full Neural Atlas
  regression set, docs/governance validation, desktop and phone-width route
  inspection, focus transfer, live status, overflow, and console checks.
- Risks and rollback: wrapper selectors can conflict with a future source-surface
  redesign. The change is isolated to the bundle contract/renderer and can be
  reverted without modifying any source read model or consumed research role.

> 2026-08-08 pre-release-readiness note — Increment 7 adds a hardened,
> loopback-only runtime and an exact release-review package. The runtime first
> validates the seven-file bundle, serves only allowlisted package files,
> refuses non-loopback binds, returns 404 for unknown paths and 405 for POST,
> and applies the frozen CSP, frame, content-type, referrer, permissions,
> cross-origin, and no-store headers to successful and rejected requests. The
> deterministic probe verifies all seven routes against manifest body hashes.
> Four readiness gates pass: static product acceptance, exact bundle integrity,
> loopback runtime behavior, and automated accessibility-contract coverage.
> The review correctly returns `NO_GO_HOSTED_RELEASE` because independent
> assistive-technology review, a selected and validated hosted environment, and
> release authority remain absent. This is local pre-release software evidence,
> not hosted-runtime, accessibility-certification, release, production, or
> scientific evidence.

> 2026-12-27 Inkling Model Atlas note — The first real-model Neural Atlas
> catalog surface is implemented as a dedicated, standalone metadata-only
> instrument for `Inkling-2-Mini-oQ4e-mtp`, without modifying the frozen
> seven-route bundle or its snapshot digests. `sno.neural_atlas_inkling2_model_atlas.v1`
> maps all 24 layers and all 49 visit states (48 layer visits plus the visit-48
> final-norm readout), binds the complete architecture/module catalog and the
> preserved v2 aggregate-only Inkling experiment package, and keeps 11 visit
> states as `MEASURED_AGGREGATE_PRESENT` and 38 as explicitly `NOT_MEASURED`.
> A separate fail-closed capture protocol and runner can capture all 49 visit
> states only after a future explicit one-shot authorization; no live session
> or model load has occurred. The v2 successor
> (`sno.neural_atlas_inkling2_model_atlas.v2`) ingests an aggregate-only
> 49-visit capture package, cross-checks the 11 overlapping v2 experiment
> visits, and computes declared loop-pass diagnostics from stored aggregate
> vectors (diagnostic only; no claim upgrade). See
> [`inkling2-model-atlas-2026-12-27.md`](inkling2-model-atlas-2026-12-27.md) and
> [`inkling2-module-tap-contract-2026-12-27.md`](inkling2-module-tap-contract-2026-12-27.md).

### Increment 0 — Freeze the read model

Deliver:

- `sno.neural_atlas_ui_read_model.v1` schema;
- allowlisted adapters for current lab index, Stage 2 aggregate packages,
  tomology packages, and OSTER synthetic packages;
- valid pass, valid fail, abstain, blocked, missing, and invalid fixtures;
- field-level source bindings; and
- a fail-closed validator.

Exit gate:

- every planned v1 mark can be mapped to a fixture field and source pointer;
- raw-payload keys are rejected;
- no research implementation is imported into the renderer; and
- the Stage 2G v3 valid-failure state is representable without special-case
  prose.

### Increment 1 — Evidence cockpit vertical slice

Deliver:

- global shell;
- workspace-manifest loader;
- context bar;
- lineage ribbon;
- gate matrix;
- failure/abstention ledger;
- evidence inspector; and
- JSON/HTML/Markdown view-state export.

Exit gate:

- an independent reviewer can trace a failed gate from Overview to source
  artifact and digest;
- hidden failures are always disclosed; and
- browser QA passes at target desktop sizes.

### Increment 2 — Frames and aggregate Shadows

Deliver:

- A/B Frame Explorer;
- metric interval components;
- preserving/destructive control comparison;
- aggregate Shadow Map;
- local-order versus topology separation; and
- table equivalents for every visual.

Exit gate:

- compatible and incompatible comparisons behave correctly;
- missing and blocked cells fail closed;
- no auto-winner or metric recomputation exists; and
- primary and replication remain separate.

### Increment 3 — Atlas and Tomology Workbench

Deliver:

- layer × family Atlas matrix;
- layer emergence profile;
- contribution-share view;
- pattern catalog;
- transition map; and
- OSTR open registry.

Exit gate:

- every structural glyph is backed by an allowed read-model field;
- ambiguity and unknown remain first-class;
- no raw coordinate or activation view slips into the bundle; and
- negative/failure fixtures remain visually prominent.

### Increment 4 — Synthetic Reconstruction playback

Deliver:

- partial-geography coverage view;
- candidate ranking and ambiguity;
- held-out diagnostic metrics;
- one-step acquisition playback; and
- active-choice versus named control summary.

Exit gate:

- every screen says synthetic and playback-only;
- candidate geometry is labeled inferred, not true;
- current control limitations remain visible; and
- no run button or execution endpoint exists.

### Increment 5 — Product proof review

Deliver:

- full fixture suite and snapshot QA;
- accessibility audit;
- performance and offline-network audit;
- scientific traceability audit;
- claim-language review;
- local packaging and launch instructions; and
- explicit go/no-go recommendation for broader implementation.

### Increment 6 — Consolidated static workspace

Deliver:

- one exact, versioned outside-Git bundle;
- one consolidated Overview shell;
- seven local primary-screen routes;
- shared navigation across every instrument surface;
- skip-to-main focus transfer, visible keyboard focus, and live route status;
- deterministic hash activation for Frames/Shadows and Atlas/Tomology; and
- deterministic no-hash fallbacks plus 390/1024/1280 responsive containment; and
- exact manifest, validation receipt, tamper detection, and local launch path.

Exit gate:

- all seven primary screens are reachable from every bundled page;
- the four validated source surfaces remain snapshot-bound and unchanged;
- the package works without outbound networking or external resources;
- the five documents expose one focusable main landmark and stay page-contained
  at the frozen responsive widths, with wide scientific matrices scrolling
  internally when needed;
- all nine static product-proof audits pass; and
- static product acceptance does not grant scientific, execution, hosted-
  release, or production authority.

### Increment 7 — Pre-release runtime and governance review

Deliver:

- a loopback-only exact-bundle HTTP runtime;
- frozen security and no-store response headers;
- seven-route body-digest and content-type probes;
- non-allowlisted-path and unsupported-method controls;
- an exact outside-Git release-review package; and
- an explicit hosted-release go/no-go recommendation.

Exit gate:

- the exact accepted bundle serves without content or route drift;
- successful and rejected responses carry the declared security headers;
- no public bind, TLS, CDN, hosted telemetry, or release authority is implied;
- automated accessibility-contract coverage stays distinct from independent
  assistive-technology review; and
- every missing external prerequisite remains a named blocking gate.

## V1 acceptance criteria

V1 is complete only when:

- the seven primary screens operate from one versioned read-model bundle;
- every quantitative and categorical mark has a field-level evidence binding;
- the product renders valid pass, valid fail, abstain, blocked, missing, not-run,
  unvalidated, and invalid states;
- Stage 2G v3 appears as operationally complete, scientifically failed,
  no-retry, and execution-blocked at the same time;
- no UI function generates or recomputes research evidence;
- primary and replication cannot be pooled;
- no raw payload or prohibited field enters a fixture, bundle, screen, or
  export;
- frame identity stays visible on every scientific screen;
- every chart has a keyboard-accessible tabular equivalent;
- failed and missing evidence cannot be hidden without a visible warning;
- an independent reviewer can reproduce a selected mark's claim path from the
  exported view manifest;
- the app runs with outbound networking disabled; and
- build, tests, accessibility checks, and browser visual QA pass.

## Product decisions to review with Zac

The following decisions are recommended defaults, not hidden assumptions:

1. **Product name:** Horizon Geometry Lab is the shell; Neural Atlas is the
   first workspace, not a separate unrelated app.
2. **V1 posture:** internal, local, read-only scientific instrument.
3. **Default view:** Evidence cockpit, not a manifold visualization.
4. **Atlas representation:** aggregate layer/family and tomology views until a
   coordinate/rendering contract exists.
5. **Tomography posture:** metadata tomology plus synthetic reconstruction
   playback; no model-facing reconstruction claim.
6. **Execution:** no run, retry, tune, or steer controls in v1.
7. **Visual direction:** dark field-lab / observatory console with evidence
   state encoded by label, icon, border, and texture as well as color.
8. **Implementation direction:** freeze the Python-produced read model first,
   then build a typed static frontend against fixtures.

## Source map

- [`../product-architecture.md`](../product-architecture.md) — product hierarchy,
  architecture layers, and original module names.
- [`product-engineering-plan.md`](product-engineering-plan.md) — earlier module
  sequencing and acceptance boundaries.
- [`local-lab-dashboard-plan.md`](local-lab-dashboard-plan.md) — implemented
  metadata-only dashboard boundary and current index model.
- [`codex-dashboard-upgrade-handoff.md`](codex-dashboard-upgrade-handoff.md) —
  field-lab visual direction and failure-first dashboard requirements.
- [`stage2g-model-entry-and-visualization-readiness-contract-2026-08-02.md`](stage2g-model-entry-and-visualization-readiness-contract-2026-08-02.md)
  — frozen aggregate UI timing, allowed sources, and no-recomputation rule.
- [`neural-geometry-tomology-research-arc.md`](neural-geometry-tomology-research-arc.md)
  — global locality, tomology object model, and mission-control implication.
- [`horizon-neural-tomography-quantum-geometry-program.md`](horizon-neural-tomography-quantum-geometry-program.md)
  — OSTER object model, partial geography, reconstruction, and active
  acquisition program.
- [`../formal-framework.md`](../formal-framework.md) — observer frame and metric
  semantics.
- [`../research-overview-map.md`](../research-overview-map.md) — evidence ladder,
  track map, and observed/derived/inferred/forecast distinctions.
- [`../reviews/stage2g-v3-development-failure-review-2026-08-04.md`](../reviews/stage2g-v3-development-failure-review-2026-08-04.md)
  — current valid negative-result fixture and no-retry boundary.

## Rollback

This is an additive planning artifact. Rollback is removal of this file and its
index entry. It creates no runtime, model, experiment, or external-state
dependency.
