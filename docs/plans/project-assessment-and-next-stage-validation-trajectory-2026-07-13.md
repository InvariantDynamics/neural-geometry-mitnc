# Project Assessment and Next-Stage Validation Trajectory

Date: 2026-07-13

## Goal

Establish one evidence-backed program state for Neural Geometry and sequence the
next stages by scientific and operational gates rather than by feature volume,
model size, or calendar pressure.

## Boundary

This assessment covers the committed baseline plus the reviewed local worktree:

- the committed repository baseline at `4f0022f` on `main` and the explicitly
  identified, uncommitted Stage 0 control-plane changes layered on it;
- Git history, package structure, tests, command contracts, plans, and reviews;
- metadata-only summaries, manifests, indexes, and gate reports under the local
  lab root `$NG_LAB_ROOT`;
- the synthetic OSTER reconstruction and one-step active-acquisition surfaces;
- the relationship among research evidence, product planning, and deferred
  steering or quantum branches.

Raw activations, raw model outputs, prompt payloads, private data, and model
weights were not reviewed as scientific content. Their presence, hashes, and
lineage were assessed only through metadata-safe artifacts.

## Non-goals

- Do not claim that SNO, H1/H2, topology recovery, behavior alignment, latent
  truth, intervention validity, or steering safety has been established.
- Do not promote synthetic reconstruction into model-facing evidence.
- Do not authorize new inference runs, model downloads, product deployment,
  quantum execution, or external publication.
- Do not treat passing repository tests as validation of the scientific thesis.
- Do not treat dashboard rendering as an evidence upgrade.

## Assumptions

- The repository and local lab are parts of one research system, but Git-tracked
  artifacts and outside-Git payloads occupy different evidence classes.
- A local payload is eligible for scientific adjudication only when its model
  revision, protocol, code state, lockfile, frame, split, artifact hashes, and
  gate report are uniquely recoverable.
- Failed and ambiguous results are first-class program outputs.
- The existing untracked essay-notes file is user-owned writing work and is not
  part of the supported project state assessed here.

## Evidence class

This is an internal multi-agent assessment and forward plan. Repository facts
and current validation results are implemented evidence. Local-lab counts and
gate outcomes are metadata-backed observations. Proposed stages are plans.
Scientific interpretations remain bounded hypotheses or recommendations.

## Assessment method

The primary review inspected the repository, recent history, local-lab metadata,
and current validation paths. Three parallel read-only assessments then reviewed:

1. scientific validity, controls, leakage, metrics, and claim maturity;
2. software architecture, runtime boundaries, CLI behavior, and maintainability;
3. program sequencing, documentation coherence, product boundaries, and risk.

The final ordering below follows the overlap among those assessments. Where the
older repo plans favored immediate multi-step OSTER work, the reviewers agreed
that metric semantics, lineage, and existing benchmark adjudication must close
first.

## Current verified state

### Repository implementation

| Surface | Verified state | Interpretation |
| --- | ---: | --- |
| Git history | 340 commits | Sustained implementation program, not a documentation-only scaffold. |
| Package | 92 Python modules; 40,478 lines | Broad executable research workbench. |
| Tests | 92 test modules; 18,967 lines | Strong local contract and regression coverage; see the validation readout below for the current passing count. |
| CLI | 204 `ng-*` entry points | Extensive governed public command surface that still needs incremental consolidation. |
| Protocols | 63 JSON files in the reviewed worktree, including 36 prompt sets | Strong fixture, metric, and governance contract substrate. |
| Documentation | 8,390 lines under `docs/` | Rich planning topology with one dated authoritative trajectory. |

Validation observed during this assessment:

```text
uv run pytest -q
795 passed in 10.64s

uv run ng-validate-prompt-set --all
36 prompt sets; valid=true

uv run ng-validate-project-governance --repo-root .
19 maturity entries; 204 documented/import-valid commands; valid=true

uv run ng-validate-formal-sno-metrics ...
formal v1 deterministic reference; valid=true

uv run ng-validate-lab-lineage-disposition ...
8 quarantined; 0 admitted; 0 unresolved; valid=true
```

Exploratory root scripts also passed Python compile or shell syntax checks. The
supported docs stage failed on a literal backlog marker in
`roadmap-and-backlog.md`; that marker is corrected alongside this assessment.

### Local lab state

The outside-Git lab root is approximately 71 GB and contains 1,326 files. Its
metadata index records:

- eight Pythia-family cyclic payload runs from 70M through 12B;
- 89 structure-recovery reports;
- 111 offline W&B run records;
- one computed G1-G7 benchmark gate report.

The one computed report, for Pythia 6.9B, is claim-blocking:

| Gate | Status | Observed result |
| --- | --- | --- |
| G1 contract integrity | Pass | Input contracts validated. |
| G2 split isolation | Pass with qualification | The declared split manifest validates, but execution rows are not yet bound to split roles. |
| G3 control expectations | Fail | Positives passed 6/6; shuffled controls failed 6/7; identity controls failed 0/2. |
| G4 statistical validity | Pass with qualification | Exact relabeling `p_upper=0.018981`; pairing, search, and split limitations keep this exploratory. |
| G5 topology validity | Fail | Cyclic positives passed 0/6; line contrasts passed 0/3. |
| G6 report completeness | Pass | Required report and metric-family surfaces present. |
| G7 claim boundary | Pass | Failed gates remain claim-blocking. |

This is useful negative evidence. It demonstrates that the control system can
block an unsupported topology claim. It does not support escalating model size
or product authority.

Seven of the eight payloads reuse the generic run-manifest ID
`run_manifest_cyclic_weekday_month_contract_v0` despite different model keys.
They must not be pooled or bulk-gated until lineage identifiers are repaired or
the affected runs are classified as legacy exploratory artifacts.

### OSTER active-acquisition state

The current one-step synthetic benchmark is internally valid and appropriately
bounded. Active selection beats the mean outcome across the enumerated action
set on all four fixtures, and the expected candidate remains in the top three on
all four. The expected candidate is rank one after acquisition on only two of
four fixtures.

The current control is not yet an independent random-policy experiment. It uses
the mean actual outcome over the same finite action set, including the selected
action. Confidence values in synthetic records are also declared constants,
not calibrated posteriors. These facts make the surface diagnostic plumbing,
not evidence of a generally effective acquisition policy.

## Multi-agent maturity assessment

| Layer | Maturity | Evidence boundary |
| --- | --- | --- |
| Research software and contract harness | High prototype maturity | Extensive tested implementation, but no stable platform or SDK boundary. |
| Claim and artifact safety | High | Strong raw-payload separation and failure visibility; older artifact code provenance needs closure. |
| Synthetic metric validity | Low-medium | Deterministic sanity checks, not measurement validation across noise, density, and missingness. |
| Open-model descriptive evidence | Low but real | Eight payloads exist; only one is gated and it is negative. |
| Confirmatory SNO evidence | None | Split execution, metric semantics, controls, and replication are not closed. |
| Topology recovery evidence | Negative in the only gated run | G5 fails for every positive and line contrast in the 6.9B report. |
| Observer generalization | Not established | Most observer outputs demonstrate schema and training plumbing. |
| Product readiness | Internal observability prototype only | Dashboards may display metadata but cannot act as validated latent maps. |
| Steering, safety, or quantum utility | None | These remain gated future branches. |

## Critical findings

### P0, locally closed in Stage 0C: measurement semantics were not frozen

The formal and executable meanings of core metrics diverge:

- formal Structural Observability includes coverage and stability in a
  multiplicative composite, while the current code uses an unweighted mean of
  other bounded components;
- formal Local Guidance Discordance is variance among multiple guidance
  directions, while the current implementation is a monotone transform of LGD;
- formal Projection Shadow language and the executable bounded transform are
  not yet one versioned quantity.

The isolated `sno.formal_metrics.v1` implementation now makes these definitions
agree at the software-contract level while preserving v0 values as immutable
compatibility proxies. Exact calculation supports are ID/hash-bound, scale and
coverage are derived rather than accepted as free scores, and validation
recomputes all internally derived fields from embedded calculation inputs while
exact-matching a bound external topology attestation whose source report remains
outside formal v1 validation. This closes
semantic implementation drift and report-internal derivation checks, not
scientific measurement validation or proof of temporal preregistration.

### P0: Existing evidence is not fully adjudicated

Eight family payloads exist, but only one has a gate report. The gated result
fails controls and topology. Additional model runs would deepen the evidence
backlog before answering the current question.

### P0, disposition-controlled in Stage 0C: cross-model lineage can collide

Generic run-manifest IDs are reused across model revisions. The current eight
payloads now have unique derived model/revision/execution-plan-schema/frame
identity slots and exact digest-bound exploratory-only dispositions. These are
legacy quarantine identities, not confirmatory protocol-provenance contracts.
Gate, report, dashboard, and family joins still fail closed; no quarantined
payload is admitted to pooled or retrospective gating.

### P0, closed in Stage 0A: validator process semantics were inconsistent

Some `ng-validate-*` commands printed an invalid structured result but did not
explicitly exit nonzero. Automation could not safely treat every validator as a
claim gate until subprocess behavior was normalized and tested. Stage 0A added a
shared fail-closed result emitter, migrated the affected commands, and added
subprocess regression coverage.

### P1: Declared split isolation is not execution isolation

The cyclic runner validates a split manifest but executes selected prompt sets
without binding each actual prompt/template/entity/model/frame row to a split
role. A G2 pass currently validates the declared contract, not end-to-end
lineage isolation.

### P1: Model benchmark statistics remain exploratory

The current exact relabeling test does not fully model positive/control pairing,
prompt-family heterogeneity, or layer/metric search. Behavior diagnostics also
show that shuffled-label controls can retain or exceed apparent task behavior,
which indicates surface-semantic contamination rather than structural
discrimination.

### P1, narrow retrospective path closed in Stage 0C: runtime and metadata concerns are coupled

The tested Stage 1 retrospective metadata path historically depended
transitively on `smoke_gpt2`, which imported Torch and Transformers at module
import time. That specific path now imports under Python `-S` without site
packages, and its model-only dependencies load inside execution functions.
Full indexing, benchmark execution, behavior analysis, and training surfaces
still require the locked runtime dependencies and include some top-level model
imports. Broader dependency-tier consolidation remains P1 work, not a Stage 1
entry blocker.

### P1: Benchmark execution is not atomic

Payload extraction, manifest emission, gate evaluation, and report packaging
are separate operations without one immutable state machine, exclusive run
directory, completion marker, or atomic package transition. Partial output can
look plausible after a failed run.

### P1: Plans and validation records have drifted

Several current-facing documents still describe implemented runners,
dashboards, and observer surfaces as future work. The local dashboard index also
precedes some later code surfaces. The repository needs one canonical maturity
ledger rather than more appended status notes.

### P2: Surface growth is outrunning consolidation

At assessment time the project had 195 CLIs, 166 schema-version constants,
large untyped dictionary contracts, and no CI workflow, lint gate, type checker,
coverage gate, or supported link checker. Stage 0B/C now governs 203 commands,
adds a local-link checker and CI workflow, and separates the retrospective
runtime path. Broader typing, lint, coverage, and package consolidation remain
open reliability work. The first remote attestation was subsequently completed
on pull request `#1` at reviewed SHA `27973e6`, Actions run `29291909131`.

### P2: Product and quantum branches are premature

The defensible near-term product is a read-only, provenance-rich experimental
observability console. A validated latent-map product, Decision Path Simulator,
quantum forecaster, or steering system would exceed the current evidence class.

## Governing program questions

The next stages should answer these questions in order:

1. Do the formal metrics and executable metrics name the same measured object?
2. Can every existing artifact be uniquely traced and adjudicated?
3. Do the measurements discriminate preserving from destructive frames under
   held-out noise, density, projection, and missingness conditions?
4. Do cyclic model results survive controls, split isolation, multiplicity, and
   model-family replication?
5. Do SNO metrics predict observer-frame failure beyond cheap baselines?
6. Only then: can active acquisition reduce observation cost while remaining
   calibrated under missing candidates, noise, and held-out geographies?

## Next-stage validation trajectory

### Stage 0: Control-plane and measurement freeze

Objective: make the research harness trustworthy enough to adjudicate evidence.

Deliverables:

- reconcile PS, SO, LGD, and LGDisc across `formal-framework.md`, code, tests,
  schemas, and report language;
- define units, directionality, normalization, missingness, uncertainty, and
  calibration policy for every claim-facing metric;
- rename any implemented proxy that does not match the formal construct;
- make every validator return structured output and exit nonzero on invalid
  input or a failed required gate;
- introduce model/revision/protocol/frame-specific run, artifact, gate, and
  report IDs;
- create one machine-readable maturity ledger with states such as implemented,
  validated, executed, gated, failed, historical, deprecated, and planned;
- refresh current-facing docs and classify root prototypes as supported,
  reference-only, or archived;
- add CI for tests, prompt validation, CLI import/conformance, docs hygiene,
  links, and secret scanning.

Go gate:

- every metric has one equation, one implementation, one unit, one version, one
  failure interpretation, and one synthetic reference test;
- every invalid validator fixture exits nonzero;
- CI is green;
- every local payload has a unique lineage slot or an explicit legacy status;
- docs and link validation pass.

Stop condition:

- any ambiguous lineage, conflicting metric definition, hash mismatch,
  validator false success, or unclassified executable surface.

Non-goals: no new inference, product UI, quantum, or steering work.

### Stage 1: Retrospective evidence closure

Objective: adjudicate the work already performed before producing more payloads.

Deliverables:

- inventory all eight Pythia runs with model revision, artifact hashes,
  originating Git commit, dirty flag, `uv.lock` hash, runtime versions, frame,
  layer policy, split policy, and hardware;
- recompute G1-G7 for every run eligible for retrospective gating under one frozen evaluator;
- archive unrecoverable runs as exploratory-only rather than inferring lineage;
- before any future payload can re-enter as eligible, require a canonical
  execution-plan/protocol digest, clean-tree or source-tree/patch identity,
  typed runtime and hardware provenance, an enforced predecessor disposition,
  and a metadata-only gate-report ID/hash;
- produce a family failure matrix by model, layer, prompt family, control role,
  and gate;
- preserve the Pythia 6.9B failure as a regression artifact;
- refresh the metadata index, dashboard, model cards, and confidence map;
- normalize and calibrate any causal or neural effect score before aggregate
  mutual-observability use.

Go gate:

- all eight payloads are either reproducibly gated or explicitly excluded;
- every valid run has a model-specific immutable report package;
- no pooled statistic hides model, prompt, layer, or control failures;
- family conclusions remain descriptive and claim-blocked where gates fail.

Stop condition:

- if lineage cannot be recovered, quarantine the run;
- if G3 or G5 failures reproduce across the family, stop scale-up and repair the
  protocol before any additional inference.

### Stage 2: Known-geometry measurement validation v1

Objective: validate the measurement system on problems where the hidden
structure and destructive mechanisms are known.

Deliverables:

- stochastic line, cycle, tree, grid, torus-like, branched, stratified, noisy,
  density-shifted, missing-patch, and out-of-library families;
- independent metric-training, calibration, primary, and replication seeds;
- identity, random projection, coordinate permutation, edge rewiring,
  degree-preserving rewiring, no-geometry, and destructive controls;
- calibrated stress/rank, neighborhood precision/recall, graph recovery,
  spectral, geodesic, and justified persistence summaries;
- genuine LGDisc fixtures with multiple competing guidance fields;
- sensitivity reports across seed, count, density, noise, projection, and
  missingness without post hoc threshold tuning.

Go gate:

- preregistered thresholds discriminate preserving and destructive frames on
  held-out primary and replication conditions with uncertainty intervals;
- metric rankings are stable across declared observer-frame perturbations;
- controls fail for the intended reason and out-of-library cases abstain.

Stop condition:

- if rankings are unstable or thresholds require evaluation-set tuning, narrow
  or redefine the metric before returning to model claims.

### Stage 3: Cyclic model benchmark v1

Objective: run one genuinely split-bound, control-complete model benchmark.

Deliverables:

- bind each actual prompt/template/entity/model/frame row to a split role and
  enforce that role in execution and evaluation;
- select layers, token positions, metrics, and thresholds only on
  metric-training and calibration partitions;
- lock primary evaluation and model-family replication sets;
- use family-paired inference with multiplicity correction;
- add lexical, token-embedding, prompt-surface, random-projection, and simple
  non-geometric baselines;
- separate local-order, topology, behavior, and projection gates;
- capture a normalized task-relevant probability surface sufficient for the
  declared behavior geometry;
- orchestrate the benchmark as an atomic state machine from plan through
  failed-preserved or report-complete status;
- rerun 70M, 160M, and 410M first; use larger models only if the small ladder
  justifies scale.

Go gate:

- G2 reflects executed row lineage rather than manifest shape alone;
- matched negative controls degrade on primary and replication sets;
- topology is adjudicated independently of local-order signal;
- corrected statistics use the declared cluster unit;
- behavior competence is reported separately from structural recovery.

Stop condition:

- if G5 remains failed across the small ladder, record a cross-model negative
  topology result and narrow the thesis to frame-relative local structural
  diagnostics rather than escalating model size.

### Stage 4: SNO predictive-value experiment

Objective: test whether SNO measurements predict observer-frame failure beyond
cheaper alternatives.

Hypothesis:

> Versioned SNO measurements provide calibrated incremental predictive value
> for held-out frame failure beyond dimensionality, reconstruction error,
> explained variance, distance correlation, trustworthiness/continuity, and
> simple classifier confidence.

Deliverables:

- controlled frame distortions across projection dimension, random projection,
  probes, sparse decompositions, metric choice, layer/token choice, and density;
- preregistered prediction targets including neighborhood loss, topology gate
  failure, behavior-geometry disagreement, readout degradation, calibration
  failure, and abstention;
- cheap baselines and no-geometry ablations;
- held-out prompt families and model families;
- calibration, uncertainty, effect-size, and failure-taxonomy reports.

Go gate:

- SNO metrics add replicated, calibrated predictive value beyond the strongest
  simple baseline on locked primary and replication sets.

Stop condition:

- if incremental value is absent, simplify or redefine SNO rather than
  expanding the scientific or product narrative.

### Stage 5: Multi-step synthetic OSTER active tomography

Objective: test active acquisition only after the measurement system is stable.

Deliverables:

- multi-step noisy episodes with fixed observation budgets and stopping rules;
- truth sometimes absent from the candidate library;
- random, coverage-greedy, uncertainty, information-gain, and oracle-reference
  policies;
- candidate-library perturbations and destructive observation controls;
- posterior calibration, regret, area under the entropy curve, observations to
  identification, graph edit, spectral/geodesic error, held-out likelihood,
  top-k containment, and abstention;
- failed and ambiguous reconstruction attempts preserved as first-class OSTER
  records.

Go gate:

- active acquisition improves held-out reconstruction and calibrated
  uncertainty over random and at least one strong classical heuristic across
  held-out geography families and seeds;
- gains survive noise, missing candidates, and candidate-library perturbation.

Stop condition:

- pause model-facing OSTER if gains are fixture-specific, disappear
  out-of-library, or create overconfident posteriors.

### Stage 6: Conditional model-facing OSTER

Objective: ingest model-derived aggregate observations without upgrading them
into latent truth.

Deliverables:

- versioned `TomographyObservation` and `PartialGeography` emitters from
  aggregate, lineage-complete model artifacts;
- append-only registry semantics with immutable provenance and uncertainty;
- calibrated uncertainty rather than declared constant confidence values;
- graph assembly, Bayesian/particle, and simple supervised reconstruction
  baselines before MFKAN-style or other neural reconstructors;
- held-out prompt prediction and explicit abstention outside supported frames;
- downstream records that retain all upstream failed cyclic gates.

Go gate:

- partial-geography records reproduce across reruns;
- model and frame provenance is complete and raw payload exclusion passes;
- held-out prediction exceeds trivial baselines with calibrated uncertainty;
- prompt-family and model-family perturbations do not erase the result.

Stop condition:

- metadata or panel identity dominates, uncertainty is uncalibrated, or apparent
  reconstruction fails held-out perturbations.

### Stage 7: Internal product proof and publication gate

Objective: expose validated state without turning the interface into authority.

Deliverables:

- one stable versioned report/read-model schema;
- a read-only Frame Explorer plus bounded Atlas and Shadow views;
- persistent panels for failed gates, missing evidence, observer frame,
  provenance, uncertainty, and claim class;
- field-level traceability from each visual statement to source artifacts;
- a frozen evidence ledger, citation audit, reproducibility bundle, and
  manuscript claim table before external publication.

Go gate:

- the UI performs no research recomputation and cannot hide failed gates;
- every field maps to a validated artifact and evidence class;
- an independent reviewer can reproduce the claim path from protocol to report;
- public language is no stronger than locked primary and replication evidence.

Stop condition:

- the product needs a single authority score, hides negative results, exposes
  raw payloads, or cannot trace a visual claim to its frame and gate report.

Non-goals: live steering, safety certification, or production control.

## Deferred branches

### Navigation and intervention

Remain simulation-only until Stage 4 shows that validated frame-fidelity metrics
predict failure. Any later intervention study must compare linear, tangent,
graph/geodesic, density-regularized, and guidance-discordance-aware paths with
full behavior distributions, off-target mass, and off-manifold risk.

### Quantum geometry forecasting

Remain paused until Stage 5 defines a stable classical reconstruction task,
compact encoding, calibrated target, and named baselines. Simulator evidence
must precede hardware. Failure to beat or complement classical methods is a
valid result and should close or narrow the branch.

### Larger and gated models

Do not use size as a substitute for protocol validity. Larger Pythia, Llama,
Mistral, or multimodal work should begin only after small-model controls,
runtime preflight, memory policy, selected-layer extraction, and lineage gates
are closed.

## Cross-stage engineering controls

- Preserve current CLI names while incrementally separating `core`,
  `contracts`, `runtime`, `benchmarks`, `observers`, `tomology`, `oster`, and
  `lab` packages.
- Move JSON I/O, hashing, atomic writes, timestamps, IDs, outside-Git guards,
  and prohibited-content policy out of model-runtime modules.
- Make Torch, Transformers, Safetensors, and W&B optional runtime dependencies
  for metadata-only validation installs.
- Introduce typed artifact envelopes and generated JSON Schema while retaining
  compatibility adapters for current versions.
- Use exclusive immutable run directories, atomic transitions, completion
  markers, resumable stages, and explicit overwrite refusal.
- Keep generated payloads outside Git and preserve failed outputs.

## Completed Stage 0A slice

The first implementation slice was Stage 0A: metric, validator, and lineage
conformance. It remained narrow enough for one reviewed change set.

Target surfaces:

- `docs/formal-framework.md`;
- `src/neural_geometry/sno_metrics.py`;
- `src/neural_geometry/benchmark_contracts.py`;
- `src/neural_geometry/cyclic_benchmark.py`;
- `src/neural_geometry/cyclic_benchmark_runner.py`;
- `src/neural_geometry/cyclic_benchmark_gates.py`;
- validator entry points registered in `pyproject.toml`;
- corresponding tests and `docs/validation.md`.

Deliverables:

1. a metric crosswalk that either reconciles or explicitly versions PS, SO,
   LGD, and LGDisc;
2. one shared validator CLI result/exit contract plus subprocess conformance
   tests;
3. a model/revision/protocol/frame-specific run-ID contract with collision
   rejection;
4. a read-only audit command that classifies the eight existing local payloads
   without rewriting them;
5. an updated validation command set.

Validation:

```text
uv run pytest -q
uv run ng-validate-prompt-set --all
uv run python scripts/validate_stage.py docs
git diff --check
```

Stop at the review boundary. Do not rerun inference, rewrite local payloads,
commit, push, publish, or begin Stage 1 adjudication in the same slice.

### Stage 0A implementation status

Implemented on 2026-07-13 at the review boundary:

- added a validated `sno.metric_semantics_crosswalk.v1` compatibility contract;
- froze v0 metric artifacts without rewriting values or upgrading claims;
- introduced a shared fail-closed validator result contract and migrated the
  remaining soft-result `ng-validate-*` entry points;
- added subprocess coverage demonstrating that an invalid validator report
  exits with status 1 while preserving structured JSON output;
- added model/revision/execution-plan-schema/frame-derived identity contracts
  for the legacy audit without treating them as confirmatory provenance;
- added and executed a metadata-only local-lab lineage audit without inspecting
  or rewriting raw payloads.

The audit found eight payloads and eight unique derived lineage IDs. Seven runs
still share one generic run-manifest ID, and all eight lack the required
confirmatory provenance fields. Therefore zero runs are eligible for
retrospective gating. Stage 0C resolves their Stage 1 entry status through exact
exploratory-only quarantine without inventing provenance.

This completes the narrow 0A slice, not Stage 0 as a whole. At the 0A review
boundary the maturity ledger, root-surface classification, CI expansion, and
final metric v1 implementations remained Stage 0 work.

### Stage 0B implementation status

Implemented on 2026-07-13 at the review boundary:

- added `sno.project_maturity_ledger.v1`, a claim-blocking and non-exhaustive
  snapshot covering 16 major software, measurement, experiment, evidence,
  product, and deferred-branch surfaces;
- added `sno.executable_surface_registry.v1`, which covers all 201 registered
  package commands and every tracked executable-like file discovered by the
  governance validator;
- classified standalone surfaces as supported, reference-only, or archived,
  with unsupported invocation explicitly unauthorized and dual-Mac bootstrap
  planning separated from mutation-capable execution;
- added fail-closed governance validation for entry-point mapping drift,
  import failures, canonical command documentation, missing artifact
  references, invalid maturity upgrades, and unclassified executable surfaces;
- added a dependency-free canonical-documentation local-link check to the docs
  and no-model stages;
- added a least-privilege CI workflow for frozen offline no-model validation,
  event-range whitespace checks, and a separately pinned repository-history
  secret scan.

The governance contracts are control-plane evidence only. They do not establish
metric validity, model topology recovery, behavior alignment, observer
generalization, OSTER effectiveness, steering safety, or product readiness. CI
configuration now exists, but the remote green-run gate cannot be claimed until
GitHub executes the workflow. The remaining local metric, retrospective-runtime,
and lineage entry work is closed in Stage 0C below.

Local validation observed at this boundary:

```text
uv run python scripts/validate_stage.py no-model
669 passed; 36 prompt sets valid; project governance valid; docs hygiene valid

Gitleaks 8.30.1 repository-history scan
334 commits scanned; no leaks found

Gitleaks 8.30.1 worktree scan
17.90 MB scanned; no leaks found
```

These checks did not run model inference or inspect raw lab payload contents.

### Stage 0C implementation status

Implemented on 2026-07-13 at the local review boundary:

- added the isolated `sno.formal_metrics.v1` protocol, pure implementation,
  deterministic reference fixture, fail-closed validator, and reference tests
  for `PSE_v1`, `PS_v1`, multiplicative `SO_v1`, `LGD_v1`, and directional
  `LGDisc_v1`, with bound calculation supports, full internal derivation
  recomputation, and an explicit bound-external-topology-attestation boundary;
- retained canonical v0 payload labels and numeric semantics unchanged while
  documenting their incompatible meanings in the external compatibility
  crosswalk as legacy inverse-error, mean-component, and bounded-LGD proxies;
- strengthened the metadata-only lineage audit against identity, artifact-set,
  collision-group, classification, and summary tampering;
- added an exact-coverage disposition registry bound to the current eight
  payload subjects: zero admitted, eight quarantined as exploratory-only, zero
  unresolved, and no family aggregation or scientific claim authority;
- preserved the Pythia 6.9B failed-gate payload as a claim-blocked historical
  regression reference;
- removed Torch and Transformers from metadata-module import time and added a
  Python `-S` regression test for the Stage 1 retrospective path;
- refreshed governance to 18 major maturity entries and 203 documented,
  import-valid package commands.

Local validation observed at this boundary:

```text
uv run python scripts/validate_stage.py no-model
769 passed; 36 prompt sets valid; project governance valid; docs hygiene valid

fresh metadata-only live lineage audit and disposition validation
8 payloads; 8 quarantined; 0 admitted; 0 unresolved; valid=true

Gitleaks 8.30.1 repository-history scan
334 commits; 8.57 MB scanned; no leaks found

Gitleaks 8.30.1 worktree scan
19.97 MB scanned; no leaks found
```

These checks did not run model inference or inspect raw lab payload contents.

The local Stage 1 lineage entry condition is satisfied. `ready_for_bulk_gating`
remains false because none of the legacy payloads has confirmatory provenance;
quarantine is the correct closure, not an evidence upgrade. Any new payload or
metadata drift invalidates the exact disposition until it is explicitly
reviewed and superseded.

The formal Stage 0 go gate is remotely attested on pull request `#1` at reviewed
SHA `27973e6`. GitHub Actions run `29291909131` completed both `Offline quality
and governance` and `Repository history secret scan` successfully. Stage 1 is
therefore formally unblocked at this reviewed boundary; this is control-plane
attestation only and does not upgrade any scientific evidence.

## Stage 1 accepted closure status (2026-07-15)

The narrow Stage 1 retrospective closure pass is implemented and remotely
accepted. It:

1. reran the metadata-only live audit and validated the frozen disposition
   registry against the unchanged eight-payload subject set;
2. preserved eight exploratory-only quarantines, zero admissions, and zero
   unresolved dispositions;
3. froze an exact family disposition matrix with eight aggregate exclusions,
   seven manifest-ID collisions, explicit provenance gaps, and complete G1-G7
   `NOT_EVALUATED_QUARANTINED` status where structured gate evidence is absent;
4. hash-bound the Pythia 6.9B failed G3/G5 report as the sole historical gated
   regression reference without treating its registry binding as confirmatory
   provenance;
5. added a no-artifact-scan metadata index, dashboard, report package, and eight
   model cards that read only the explicit matrix plus repo contracts; and
6. prevented cross-model gate leakage so only the bound 6.9B card carries the
   historical G3/G5 failures.

The pass ran no inference, did not traverse or inspect raw payload contents,
did not enumerate W&B runs, and did not recompute legacy gates. Closure is by
exact exclusion, not evidence upgrade. A future payload, metadata drift, or
superseding confirmatory disposition reopens the subject-set condition.

GitHub Actions run `29432773456` passed both `Offline quality and governance`
and `Repository history secret scan` on full Stage 1 commit
`111bcd6fa29afacee262c7c16660f946c1c614ee`. The maturity ledger therefore
records Stage 1 as implemented, validated, executed, and gated. This is remote
control-plane attestation only; it does not admit any quarantined payload or
upgrade the historical G3/G5 failure into confirmatory evidence.

## Stage 2A contract through Stage 2E one-shot primary boundary

The smallest Stage 2 slice is now the known-geometry preregistration protocol
and leakage firewall. It freezes an initial stochastic line/cycle pilot, the
later family universe, matched positive and destructive controls, no-geometry
rejection, out-of-library abstention, four disjoint split roles and four
declared disjoint seed namespaces, a digest binding to formal-v1 metrics,
calibration-only scale and threshold locking, latent-instance resampling,
target/truth isolation, matched latent/nuisance digests, a single
condition-invariant threshold scope, pre-calibration analysis-spec requirements,
control-role recognition bypass without expected-label injection, an exact
artifact digest chain, and outside-Git report rules.

Stage 2B now implements the separately validated deterministic generator path.
It materializes the frozen line/cycle, matched preserving/destructive,
no-geometry, and out-of-library cases in memory across all four split roles and
both declared seeds. Validation proves byte-identical regeneration for equal
inputs, semantic rather than identifier-only variation across latent seeds,
matched latent/nuisance digests, exact coverage, disjoint seed namespaces, and
an observer adapter restricted to the observed frame. The outside-Git package
persists digests and validation metadata only, not coordinates, latent truth,
scoring targets, observed frames, metric values, or model outputs.

Stage 2C now freezes the smallest pre-calibration analysis contract. It selects
`PS_v1` as the primary endpoint and `PSE_v1` as its audit companion; retains one
global condition-invariant threshold; constrains fitting to calibration only;
requires perfect preserving, destructive, no-geometry, and abstention control
behavior before a lock may be created; fixes a deterministic conservative
tie-break; and specifies a 95% family-stratified percentile cluster bootstrap
with 10,000 resamples over latent fixture instance seeds. Primary and
replication intervals must remain separate, and matched controls travel
together during resampling.

Stage 2D now closes that calibration-only boundary. It uses disjoint
`CALIBRATION` latent instances for scale fitting and threshold selection,
selects `PS_v1` scale `0.993041401022` and global threshold `0.956320231636`,
and binds the upstream protocol, generator-validation, analysis-specification,
calibration-support, and candidate-table digests in an exact two-file
outside-Git package. Exactly one of seven candidates passes every frozen
control constraint. Raw coordinates, target matrices, and observed distance
vectors are not persisted.

Stage 2E executed the preregistered `PRIMARY_EVALUATION` slice once against the
unchanged lock and preserved a valid `FAIL_CONTROLS` package. Eleven of twelve
decisions matched, but `line_identity` latent index `0` scored
`PS_v1 = 0.948257770161`, below the frozen `0.956320231636` threshold, and was
incorrectly rejected. Preserving recall was `0.75`, reject recall `1.0`,
balanced accuracy `0.875`, and out-of-library abstention `1.0`; the
family-stratified clustered intervals were also executed as specified. No scale,
threshold, observer, metric, or decision rule was changed, and replication was
not read. Stop here: Stage 2F replication is blocked. A future protocol version
would require fresh preregistration and disjoint calibration/held-out support;
it must not retune this frozen version from primary feedback. This is useful
synthetic negative evidence, not model-facing or scientific validation.

Stage 2F0 froze the contract-only redesign boundary. It binds the exact
failed v1 package for lineage while forbidding its metric values from v2
selection, reserves fresh disjoint development/calibration/primary/replication
seed namespaces, and defines a development nuisance grid over observation noise
and missingness. The v1 observed-score rule is diagnostic-only; the eligible v2
candidate is a max-margin midpoint under one global scale, with per-family scale
retained only as a diagnostic ablation. Stage 2F1 implements and validates the
exact outside-Git plan that was used for the later authorized execution.
It splits the 16 development clusters into fit and check halves, isolates
scale-fit and threshold-fit subroles inside fit, freezes the 12-cell workload at
1,152 cases and 106,368 planned pair observations, and requires an explicit
future execution flag. Stage 2F2 implements the fail-closed runner,
fit-separation stop, fixed-candidate check, diagnostic-only ablations, and exact
digest-and-aggregate package validator. The full frozen development workload
then ran once after explicit authorization and passed all 12 check cells with a
minimum two-sided margin of `0.108910005248`. Stage 2F3 binds that exact package
while admitting only the tested global-scale and max-margin-midpoint
procedures. It freezes disjoint calibration, primary, and replication supports
without copying development numeric candidates or reading reserved data.
Stage 2F4 then consumed calibration once and passed, freezing global scale
`0.999439816703` and threshold `0.782257923852`. Stage 2F5 consumed primary once
and passed all 1,152 cases with minimum margin `0.083186905060`. Stage 2F6
consumed the independent replication split once and passed all 1,152 cases with
minimum margin `0.087597704689`; its four separately reported 10,000-resample
intervals were `[1.0, 1.0]`. None of these splits may be rerun or refit under
the same preregistration, and primary plus replication must remain separate.

This closes the Stage 2F v2 line/cycle `PS_v1` pilot through independent
synthetic replication. It does not close this plan's broader Stage 2 family,
multi-metric, and observer-frame perturbation requirements. Stage 3 execution,
model-facing metric validation, and scientific claims remain unauthorized.
See the
[Stage 2F6 replication evidence review](../reviews/stage2f6-known-geometry-v2-replication-evidence-review-2026-08-02.md)
for the exact artifact hashes and adjudication.

Stage 2G now adjudicates the smallest bridge from that partial closure to one
new model-facing experiment. Before model entry, fresh disjoint synthetic
support must validate observer-frame ranking stability and a topology-sensitive
adapter across line, cycle, and tree families with preserving, rewiring,
no-geometry, and abstention controls. A separate payload-free Stage 3A contract
must then bind the execution rows, metrics, baselines, split roles, cluster
units, resource stop rules, and artifacts. Only Pythia 70M becomes eligible for
separate one-shot authorization at that point; 160M and 410M remain sequential,
and 1B-plus models remain blocked until the small ladder is adjudicated.

The existing metadata-only dashboard makes read-model and wireframe design
appropriate now. Dashboard implementation may absorb the frozen Stage 2G and
Stage 3A aggregate schemas before the first 70M run, but it must not recompute
metrics or become an execution authority. See the
[Stage 2G model-entry and visualization readiness contract](stage2g-model-entry-and-visualization-readiness-contract-2026-08-02.md)
for the exact minimum gate, deferred full-Stage-2 work, and UI timing.

The Stage 2G machine-readable preregistration, deterministic generator,
premeasurement analysis specification, and guarded training/calibration runner
are now implemented and payload-free-preflight validated. The three canonical
contract digests are
`5cbde3a1e731f7d66c01eae22a5b9610c554c66c19758a0fbb5d79f9b37f3826`,
`0ac2f6aca4e838f70f3a598f6bed43d8ebe3b5b121f91af306db58924bfc5ea6`,
and `29629b3095454976a04f5c961543375ea9f41d0db5fadccfd80a401ac4e459de`.
The generator traverses only 324 explicit nonreserved sentinel cases while the
reserved 20,736-case workload remains metadata. The analysis contract freezes
parameter-selection, uncertainty, ordering, failure, aggregate-output, and UI
read-model semantics. No reserved support or metric value has been generated
or read during implementation validation. The metric-training split was then
consumed exactly once and passed as
`stage2g_metric_training_lock_9d9e7e159ca1da6eb140`, freezing formal scale
`0.999594074133`, local radius `0.6653932671`, and 19 topology candidates.
The exact aggregate package remains outside Git and is reviewed in
[the Stage 2G metric-training lock receipt](../reviews/stage2g-known-geometry-metric-training-lock-review-2026-08-02.md).
The calibration split was then consumed exactly once against that lock and
failed as `stage2g_calibration_lock_d45935d44f425f630bd8`. Abstention remained
perfect, but the minimum nuisance-cell balanced accuracy was
`0.977430555556`, the selected threshold had negative two-sided margin
`-0.444807331669`, and topology accuracy ranged from `0.0` to
`0.222222222222`. The exact aggregate package and stop adjudication are
preserved in
[the Stage 2G calibration lock receipt](../reviews/stage2g-known-geometry-calibration-lock-review-2026-08-02.md).
This version cannot proceed to primary, replication, Stage 3A, or models. The
next smallest gate is a versioned failure-review and redesign contract without
execution or post hoc reuse of the consumed calibration support.

## Risks and rollback

| Risk | Control | Rollback |
| --- | --- | --- |
| Metric renaming breaks artifacts | Version the metric contract and keep compatibility readers. | Revert the compatibility layer while preserving the new crosswalk as a review artifact. |
| Legacy lineage cannot be reconstructed | Classify affected payloads as exploratory-only. | Exclude them from family summaries; do not invent provenance. |
| Gate repair creates post hoc success | Freeze evaluator versions and preserve the original 6.9B report. | Restore the previous evaluator and report both versions with explicit differences. |
| Consolidation breaks 238 CLIs | Preserve command names and add import/subprocess conformance tests. | Revert internal moves without changing artifact versions. |
| UI pressure outruns evidence | Keep product work after predictive and OSTER gates. | Fall back to the metadata-only internal dashboard. |
| Raw artifacts enter Git | Retain outside-Git guards, secret scans, and payload-key validators. | Remove the artifact from the change and rotate credentials if any secret was exposed. |

The plan began as documentation-only; Stage 0A now has supported code and tests.
Rollback should remove the new crosswalk, lineage, and validator-conformance
surfaces together, restore the prior validator entry-point behavior, and remove
the Stage 0A validation commands. The read-only audit output under `/tmp` is
disposable; no local payload was rewritten.
