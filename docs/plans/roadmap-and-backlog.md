# Validation Trajectory Map and Backlog

## Goal

Sequence the SNO and Horizon Geometry Lab work into reviewable milestones with clear acceptance gates.

## Boundary

This Validation Trajectory Map covers repo-local planning, implemented validation surfaces, future research workbench milestones, product artifact sequencing, and validation backlog. It does not schedule cross-repo implementation or production deployment.

## Non-goals

- Do not treat target windows as delivery commitments without artifact gates.
- Do not start product UI before report and artifact contracts stabilize.
- Do not skip negative controls, baselines, or failure reports to accelerate demos.

## Assumptions

- Artifact contracts are the first dependency.
- Synthetic fixtures come before model activation benchmarks.
- Cluster-aware manifests come before confirmatory permutation or bootstrap tests.
- Local GPT-2/Pythia/TinyLlama validation comes before cloud or Scout-class benchmark runs.
- The 36GB M5 Max plus M5 Pro worker is a planned local validation tier for fixtures, manifests, exploratory extraction, and medium-model probes; it is not evidence of benchmark throughput, model fit, distributed extraction, or cloud-readiness.
- Product prototypes consume stable report artifacts.
- Expanded benchmarks follow the cyclic benchmark only after validation discipline is proven.

## Evidence class

This map is a mixed artifact: completed milestones describe implemented repo-local validation surfaces, while later milestones remain planned engineering artifacts. No milestone asserts model-level SNO evidence, topology recovery, arithmetic mechanisms, steering safety, or production readiness unless a validator explicitly upgrades the evidence class.

> 2026-07-13 control-plane status — Formal v1 metric software semantics,
> fail-closed validator behavior, exact legacy-payload disposition, and the pure
> retrospective import boundary are locally implemented and tested. All eight
> current legacy Pythia payloads are explicitly quarantined; none is admitted to
> retrospective gating or family aggregation. Stage 0 is remotely attested at
> reviewed SHA `27973e6`. The Stage 1 local closure pass now records eight exact
> aggregate exclusions, seven manifest-ID collisions, and the sole historical
> Pythia 6.9B G3/G5 failure without recomputing any legacy gate. Stage 1 is
> remotely accepted on full SHA `111bcd6fa29afacee262c7c16660f946c1c614ee` by
> GitHub Actions run `29432773456`, where both required jobs passed. Stage 2A
> freezes the known-geometry preregistration and leakage firewall. Stage 2B now
> validates a deterministic in-memory pilot generator and digest-only
> outside-Git package; it does not select an observer, metric, estimator,
> threshold, or scale and does not produce measurement evidence. Stage 2C now
> freezes the pre-calibration `PS_v1` decision, objective, tie-break, failure,
> and latent-instance bootstrap rules without reading calibration values or
> selecting a numeric threshold or scale. Stage 2D now validates and freezes the
> calibration-only global scale `0.993041401022` and threshold `0.956320231636`
> from disjoint `CALIBRATION` latent instances in an exact outside-Git package.
> Stage 2E then executed the one-shot `PRIMARY_EVALUATION` against that unchanged
> lock. Eleven of twelve decisions matched, but one preserving line instance
> scored `PS_v1 = 0.948257770161` below the frozen threshold, producing a valid
> `FAIL_CONTROLS` result. No refit or retry occurred; replication remains unread
> and blocked. Stage 2F0 completes the failure-review decision by freezing a
> contract-only redesign: v1 primary evidence is quarantined from selection,
> fresh v2 namespaces are reserved, and a development-only nuisance/margin gate
> is specified. Stage 2F1 now freezes and validates the separate outside-Git
> execution plan: an eight-cluster fit half, disjoint scale-fit and threshold-fit
> subroles, an eight-cluster check half, 12 nuisance cells, 1,152 cases, and
> 106,368 planned pair observations. Stage 2F2 implemented the guarded runner
> and then executed the frozen workload once after explicit authorization. The
> fixed-candidate check passed all 12 nuisance cells with a minimum two-sided
> margin of `0.108910005248`; no refit or retry occurred. Stage 2F3 now binds
> that exact package and freezes the disjoint calibration, primary, and
> replication contracts without copying the development numeric candidates or
> reading reserved support. Stage 2F4 calibration, Stage 2F5 primary, and Stage
> 2F6 replication were then consumed once and passed without refit, closing only
> the v2 line/cycle `PS_v1` pilot. Stage 2G subsequently passed metric training
> but failed its one-shot calibration gate: abstention passed, while `PS_v1`
> separation and the topology adapter failed their frozen criteria. Neither
> Stage 2G split may be rerun. Static failure review then confirmed global
> `PS_v1` overlap, topology target/adapter identifiability and missingness
> problems, and family-ID routing rather than observer-derived abstention. The
> next bounded gate is a machine-readable Stage 2G v2 redesign contract without
> execution; held-out and model execution remain blocked.
> This is an execution-state statement, not an SNO evidence upgrade.

## Milestone 0: Planning and contract freeze

Status: implemented as the documentation and contract spine; ongoing updates preserve claim discipline.

Deliverables:

- engineering master plan;
- software build plan;
- local MacBook validation plan;
- artifact contracts plan;
- research engineering plan;
- product engineering plan;
- experiment engineering plan;
- safety and validation plan;
- Validation Trajectory Map and backlog.

Definition of done:

- docs indexed from README/docs index;
- internal links resolve;
- claim discipline preserved;
- supported code changes have explicit validation commands;
- no secret-like content.

## Milestone 1: Research workbench skeleton

Status: substantially implemented for synthetic controls, prompt-set contracts, report packages, and benchmark contracts.

Start from [`software-build-plan.md`](software-build-plan.md). Phase 0 repository-state closure and Phase 1 contract baseline must pass before synthetic metrics or model benchmarks begin.

Deliverables:

- repository state decision for `artifact_contracts.py`;
- dependency metadata and importable supported code path if the prototype is promoted;
- frame manifest parser;
- cluster manifest schema or equivalent cluster assignment contract;
- split-role and gate-report contracts;
- simulation-only enforcement for intervention/path artifacts;
- synthetic fixtures;
- Projection Shadow Error / Projection Shadow score implementation;
- synthetic positive/control experiment summary;
- synthetic sensitivity summary by count and seed;
- synthetic topology summary adapter;
- synthetic sensitivity report package and validator;
- initial tests.

Definition of done:

- `uv run pytest` passes;
- supported code imports in the documented environment;
- G1-G7 gate report fixture validates machine-readable status;
- confirmatory statistical metadata rejects prompt-level clustering;
- missing or false `simulation_only` fails validation for path/intervention artifacts;
- fixture reports emitted;
- synthetic experiment summary passes positive/control expectations;
- synthetic sensitivity summary reports condition-level positive/control results;
- synthetic topology summary reports expected circle, line, tree, and destructive-projection control behavior;
- synthetic report package renders JSON and Markdown from the same summary;
- synthetic report package validator rejects missing Markdown, missing limitations, wrong claim class, and destructive-control failures;
- synthetic sensitivity report package validator rejects missing conditions, aggregate-only Markdown, and destructive-control failures;
- invalid frame fixtures fail predictably;
- `docs/validation.md` updated with commands.

## Milestone 2: Cyclic benchmark v0

Status: contract/payload/diagnostic substrate implemented; benchmark evidence remains gated.

> SME update note — Milestone 2 now includes the implemented cyclic tomology diagnostic chain as a metadata-only observer layer: abstraction decomposition, tomography atlas, layer profile, pattern catalog, transition matrix, and OSTR. This improves failure taxonomy and future dataset design, but it does not satisfy benchmark evidence or steering gates.

> ML/AI SME status note — The repo now includes signature/fidelity row, baseline-observer, surrogate-comparison, MFKAN-style diagnostic training, replay/sensitivity, activation-backed row, activation-aligned training, activation-aligned sensitivity, activation observer gate, and activation observer family scale-up readiness surfaces. These satisfy the original baseline-before-neural sequencing requirement as diagnostic plumbing and add a conservative claim-blocking gate, but they do not upgrade evidence class. The next dependency is lab/dashboard visibility for family readiness before any cross-model payload execution or product claim.

Deliverables:

- open model selection note;
- prompt templates for weekdays and months;
- prompt templates for clock hours, compass octants, chromatic notes, modulo-ten residues, letter lines, operation-based modulo-ten addition, and month-offset addition;
- activation capture manifest;
- behavior distribution manifest;
- frame comparison report;
- benchmark run manifest, emitted metadata manifests, G1-G7 gate evaluation, cyclic family diagnostics, and behavior diagnostics;
- first experiment report.

Definition of done:

- benchmark reruns from manifest;
- baselines included;
- limitations documented;
- raw prompts, activations, logits, model outputs, metric arrays, and payload rows remain outside Git;
- no production steering claims.

## Milestone 2.5: Signature/fidelity surrogate observer layer

Status: diagnostic substrate implemented through metadata-only and activation-aligned observer surfaces, the A9 activation observer gate, and A10a family scale-up readiness; evidence escalation remains blocked unless gates pass and remain visible.

Deliverables:

- OSTR-derived signature/fidelity dataset, split assignment, and baseline observer;
- metadata-only MFKAN-style surrogate, training contract, training run, comparison, replay, and sensitivity reports;
- activation extraction report/package, activation rows, baseline observer, metadata-vs-activation comparison, target alignment, aligned rows, aligned baseline, aligned comparison, aligned training contract, aligned training run, aligned training comparison, and aligned training sensitivity package;
- activation observer gate report/package over A1-A8 surfaces;
- activation observer family scale-up readiness report/package over model ladder metadata and per-model gate reports;
- validators and command contracts in `docs/validation.md` for each supported surface.

Definition of done:

- every observer row declares provenance, split role, leakage group, feature-family boundary, and claim classification;
- neural/MFKAN-style reports compare against simple baselines and preserve shuffled-label/randomized-feature/control degradation visibility;
- sensitivity reports expose condition-level seed/hidden-unit outcomes without aggregate-only pass hiding;
- reports remain metadata-only and do not render prompts, raw activations, tensors, logits, behavior rows, distance matrices, metric arrays, model outputs, or model weights;
- no claim of SNO validity, topology recovery, DSSM truth, arithmetic mechanism discovery, behavior alignment, steering readiness, or production safety;
- failed activation observer gates block model-family scale-up and remain visible as valid diagnostic outputs;
- missing model gates and runner/cache readiness gaps remain explicit family-scale blockers.

Next dependency:

- A10b lab/dashboard visibility: expose activation observer gates, family readiness, missing payloads, and failed gates in metadata-only lab surfaces before cross-model payload execution.

## Milestone 3: Product artifact contract

Status: planned. Product artifacts should consume stable metadata/report packages after the activation-backed gate surface exists; they should not depend on raw payloads or neural surrogate scores as authority.

Deliverables:

- `report.json` stable draft;
- example report fixture;
- product surface field map;
- Frame Explorer acceptance criteria;
- Manifold Atlas acceptance criteria.

Definition of done:

- product docs consume report fixture;
- no private algorithm detail exposed;
- every UI field maps to an artifact field.

## Milestone 4: Path simulator prototype

Deliverables:

- path report contract;
- linear path baseline;
- graph/geodesic path baseline;
- path naturalness metrics;
- simulation-only UI or report view.

Definition of done:

- simulator cannot execute live steering;
- safety gate visible in docs and UI copy;
- off-target metrics present.

## Milestone 5: Expanded benchmark suite

Deliverables:

- sequential benchmark;
- graph/tree benchmark;
- operational toy benchmark;
- sensitivity analysis across layers, prompts, and metrics;
- failure-mode report.

Definition of done:

- each domain has expected geometry and baselines;
- failures are classified;
- claims remain benchmark-relative.

## Milestone 6: Research/product demo

Deliverables:

- technical memo;
- benchmark result bundle;
- Frame Explorer demo;
- Manifold Atlas demo;
- Shadow Map demo;
- Decision Path Simulator demo;
- investor/research slide draft.

Definition of done:

- report supports the public claim;
- demo explains frame dependence without overclaiming;
- product story remains analysis-first.

## Backlog

### Contracts

- Decide whether `artifact_contracts.py` is supported code or a non-executable draft/reference artifact.
- Add dependency metadata and import validation if supported code remains in the repo.
- Add `SplitRole`, `SplitAssignmentManifest`, `SafetyGateResult`, and `GateReport` contracts. Status: contract-only split-assignment and G1-G7 gate-report fixture validation implemented in `ng-validate-benchmark-contract`; benchmark-emitted reports remain pending.
- Add cluster manifest schema keyed by concept, exemplar, template, seed, model, and frame. Status: implemented for `sno.cluster_manifest.v0`.
- Reject prompt-level clustering for confirmatory inference. Status: implemented in `ng-validate-cluster-manifest`.
- Require `simulation_only: true` for every intervention or path artifact.
- Define JSON Schema files for frame, dataset, activation, behavior, geometry, metric, path, and experiment reports.
- Add small example manifests.
- Add schema validation tests.

### Research

- Immediate requirement: normalize causal/neural observability effect scores before
  mutual-observability aggregation. Any raw intervention, decoder-gain,
  activation-effect, or surrogate-observer score must expose its raw value,
  normalized/clipped value, calibration context, and denominator/scale guard
  before it is used in harmonic mutual-observability scoring or claim-facing
  reports.
- Implement synthetic fixture generator. Status: implemented for circle, line, tree, and destructive-projection controls through `ng-synthetic-fixture`.
- Implement cluster-aware permutation or hierarchical bootstrap tests.
- Implement distance-preservation metrics. Status: implemented for synthetic-only scale-fitted Projection Shadow Error sanity reports; model-activation metrics remain pending.
- Implement synthetic positive/control experiment summary. Status: implemented through `ng-synthetic-experiment-summary`.
- Implement synthetic sensitivity summary. Status: implemented through `ng-synthetic-sensitivity-summary` for count and seed sensitivity over synthetic-only fixtures.
- Implement topology summary adapters. Status: implemented for deterministic synthetic threshold-graph signatures through `ng-synthetic-topology-report` and `ng-synthetic-topology-summary`; persistent homology and model-activation topology remain pending.
- Implement synthetic report package renderer. Status: implemented through `ng-synthetic-report-package`.
- Implement synthetic report package validator. Status: implemented through `ng-validate-report-package`.
- Implement synthetic sensitivity report package renderer and validator. Status: implemented through `ng-synthetic-sensitivity-report-package` and `ng-validate-sensitivity-report-package`.
- Implement LGD estimator for Local Geodesic Distortion and LGDisc estimator for Local Guidance Discordance.
- Implement bootstrap confidence intervals.
- Implement prompt-template split runner.
- Build OSTR-derived signature/fidelity dataset. Status: implemented as a diagnostic dataset/split surface with explicit row-level provenance; evidence class remains repository-defined observer-label prediction, not latent-geometry truth.
- Train baseline surrogate observers over OSTR/signature/fidelity rows before any MFKAN surrogate observer. Status: implemented for diagnostic metadata rows; neural/MFKAN-style observers remain interpretable only against those baselines and controls.
- Build activation-backed and activation-aligned signature/fidelity rows, baseline observers, comparisons, training contracts, diagnostic neural runners, and sensitivity packages. Status: implemented through A8 in [`activation-backed-observer-engineering-plan.md`](activation-backed-observer-engineering-plan.md).
- Implement activation-backed structural-observability gate report. Status: implemented as A9; preserves failed baselines, negative controls, calibration/abstention, sensitivity, raw-payload exclusion, and explicit non-claims.
- Apply activation observer contracts across model-family scale. Status: A10a metadata-only family scale-up readiness implemented; A10b lab/dashboard visibility and actual cross-model payload execution remain planned.

### Product

- Define Frame Explorer UI data contract.
- Define Manifold Atlas UI data contract.
- Define Shadow Map UI data contract.
- Define Path Simulator UI data contract.
- Draft analysis-only copy for steering surfaces.

### Experiments

- Add local GPT-2 small smoke test after dependency setup.
- Add hardware feasibility records for any M5 Max, M5 Pro, MLX, or llama.cpp execution path before using it for benchmark evidence.
- Add letters negative control before hypothesis-facing cyclic claims.
- Add Pythia and TinyLlama only after GPT-2 and synthetic gates pass.
- Select first open model.
- Define weekday prompts.
- Define month prompts.
- Define sequential labels.
- Define graph/tree toy domain.
- Define operational queue-collapse toy domain.

### Validation

- Maintain the implemented canonical-documentation local-link check in the docs and no-model stages.
- Require successful `Offline quality and governance` and `Repository history secret scan` jobs on the reviewed SHA before declaring the corresponding stage accepted and gated.
- Add fixture regeneration command.
- Add benchmark report validation command.
- Add claim-class review checklist.

## Priority order

1. Artifact contracts.
2. Cluster manifests and local statistical validation.
3. Synthetic fixtures.
4. Metric engine.
5. GPT-2-small local smoke test.
6. Cyclic benchmark.
7. Report schema.
8. Frame Explorer.
9. Manifold Atlas.
10. Shadow Map.
11. Path Simulator.
12. Expanded benchmarks.

## Validation path

Current validation is no longer docs-only. Supported commands are listed in `docs/validation.md` and include pytest, prompt-set validation, synthetic positive/control gates, smoke-suite validation/report packaging, benchmark contract validation, cyclic benchmark planning/payload helpers, gate evaluation, emitted metadata manifests, and diagnostic observer reports.

Future milestone validation must cite exact commands, artifact IDs, claim classes, and failure-preservation rules in `docs/validation.md`.

## Risks and rollback

- **Schedule gravity:** dates override artifact gates. Control: milestones close only on definitions of done.
- **Demo pressure:** path simulator ships before safety gates. Control: keep simulator after report schema and benchmark outputs.
- **Backlog sprawl:** too many contracts before fixtures. Control: priority order starts with frame/artifact contracts and synthetic fixtures.

Rollback is a Git revert for documentation-only sections. Implemented milestone rollback must preserve cited validation reports, metadata envelopes, and benchmark failure records.
