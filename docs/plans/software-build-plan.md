# Software Build Plan

## Goal

Define the smallest safe software sequence for turning the current SNO planning package into executable, testable research scaffolding.

## Boundary

This plan covers repo-local software work for artifact contracts, synthetic fixtures, metric sanity checks, validation commands, and report packaging. It does not authorize benchmark claims, product UI, production steering, clinical claims, or cross-repo runtime integration.

## Non-goals

- Do not run open-model benchmarks before contracts, fixtures, and validation commands exist.
- Do not build product UI before report artifacts stabilize.
- Do not implement steering or path execution surfaces beyond offline, simulation-only report artifacts.
- Do not commit generated activation dumps, model outputs, customer data, secrets, or private Horizon/DKM algorithms.
- Do not claim contract freeze until import, tests, and gate reports pass in the repo environment.

## Assumptions

- `artifact_contracts.py` is currently a reviewed prototype, not a supported package.
- The first software milestone should close the blockers recorded in the archived internal package review.
- The repo must stop calling itself docs-only once executable code, dependency metadata, and tests are promoted.
- Small synthetic fixtures and golden reports may be committed only when they are intentional validation artifacts.

## Evidence class

This is a **planned engineering artifact**. It defines the proposed implementation order and acceptance gates; it does not assert that any software milestone is complete.

## Build invariant

No code path may emit a geometry, metric, report, path, or figure unless the artifact names the observer frame that produced it.

## Phase 0: Repository state closure

Objective: remove ambiguity between documentation-only state and executable prototype state.

Deliverables:

- decision on whether `artifact_contracts.py` remains a prototype or becomes a supported package;
- dependency metadata sufficient to import supported Python code;
- `docs/validation.md` updated with exact commands;
- README and `AGENTS.md` wording aligned with the executable state.

Acceptance gates:

- supported code imports in a clean repo environment;
- validation commands are explicit and reproducible;
- docs do not claim docs-only status if supported code exists;
- unsupported prototypes are clearly labeled as draft/reference artifacts.

## Phase 1: Contract baseline

Status: partially implemented for contract-only split-assignment and G1-G7 gate-report fixture validation through `ng-validate-benchmark-contract`. Frame, intervention/path, and benchmark-emitted report contracts remain planned.

Objective: implement the minimum schema layer needed to reject invalid experiment state before any model benchmark runs.

Deliverables:

- `SplitRole` enum with `METRIC_TRAINING`, `CALIBRATION`, `PRIMARY_EVALUATION`, and `REPLICATION` roles;
- `SplitAssignmentManifest` recording prompts, exemplars, templates, seeds, and role assignments;
- `SafetyGateResult` with gate name, threshold, observed value, status, and justification;
- `GateReport` with overall status, human-review fields, and machine-readable gate results;
- `simulation_only: true` on every intervention or path artifact;
- validators for missing frame metadata, missing split roles, split leakage, and false or missing `simulation_only` values.

Acceptance gates:

- valid fixtures pass contract validation;
- invalid frame fixtures fail predictably;
- intervention/path fixtures fail unless `simulation_only` is true;
- gate report output is machine-readable and cites G1-G7 status.

## Phase 2: Synthetic fixture workbench

Status: implemented for deterministic circle, line, tree, and destructive-projection reports through `ng-synthetic-fixture`.

Objective: test metric behavior on known, deterministic geometries before touching model activations.

Deliverables:

- deterministic synthetic fixtures for circle, line, and tree geometries;
- fixture manifests with frame IDs, seeds, metric definitions, and expected geometry notes;
- fixture regeneration command;
- small golden reports suitable for source control.

Acceptance gates:

- fixture generation is deterministic for fixed seed and version;
- fixtures include negative or distortion controls;
- generated reports identify evidence class as synthetic metric sanity only;
- no fixture implies model-internal or scientific validation.

## Phase 3: Metric sanity engine

Status: implemented as a synthetic-only, scale-fitted Projection Shadow Error sanity report through `ng-synthetic-metric-report`, with count/seed sensitivity summarized by `ng-synthetic-sensitivity-summary` and deterministic threshold-graph topology signatures summarized by `ng-synthetic-topology-summary`. This does not validate Projection Shadow Error, Projection Shadow score, or topology recovery on model activations.

Objective: implement only the first metric path needed to prove the artifact pipeline works.

Deliverables:

- Projection Shadow Error / Projection Shadow score v0 over synthetic geometry artifacts;
- distance-preservation summary with input/output artifact references;
- minimal topology summary adapter after Projection Shadow Error passes fixtures;
- tests for normal, distorted, and invalid-frame cases.

Acceptance gates:

- `uv run pytest` or the documented equivalent passes;
- metric reports cite frame, input artifacts, method, limitations, and evidence class;
- topology reports cite frame, input artifacts, adapter method, limitations, and evidence class;
- distorted fixtures produce worse preservation scores than identity or expected baselines;
- no benchmark, steering, or product readiness claim is emitted.

## Phase 4: Report package draft

Status: implemented for the synthetic positive/control summary through `ng-synthetic-report-package` and `ng-validate-report-package`, and for the synthetic sensitivity summary through `ng-synthetic-sensitivity-report-package` and `ng-validate-sensitivity-report-package`; broader model-benchmark report packaging remains pending.

Objective: produce the first stable report package that product and research plans can consume later.

Deliverables:

- `report.json` draft schema;
- `report.md` fixture rendered from the same data;
- claim-class field for every material result;
- validation failure taxonomy in report output.

Acceptance gates:

- report package validates from committed fixture data;
- every chart or metric has frame metadata;
- every limitation appears in both machine-readable and human-readable outputs;
- product surfaces remain consumers of reports, not raw private internals.

## Deferred work

- Open-model activation capture.
- Weekday/month cyclic benchmark execution.
- Behavior distribution capture.
- Product UI, API, and service surfaces.
- Path simulator UI.
- Any production steering, safety certification, clinical, regulatory, or deployment claim.

## Validation path

For this plan change:

- read changed files;
- check local Markdown links;
- search for placeholder-marker drift;
- search for obvious secrets;
- confirm claim language remains planned and analysis-only.

For future code changes, update [`docs/validation.md`](../validation.md) with the exact command set before reporting completion.

## Risks and rollback

- **Prototype promotion risk:** existing code may be mistaken for supported infrastructure. Control: Phase 0 explicitly decides prototype versus package.
- **Metric authority risk:** a synthetic metric pass may be mistaken for model evidence. Control: report evidence class as synthetic sanity only.
- **Control drift risk:** path artifacts may imply steering capability. Control: require `simulation_only: true` and keep runtime execution out of scope.
- **Artifact bloat risk:** generated data enters Git. Control: only commit small intentional fixtures and golden reports.

Rollback is a Git revert while this remains documentation. After code exists, rollback must preserve validation reports needed to explain failed or superseded artifacts.
