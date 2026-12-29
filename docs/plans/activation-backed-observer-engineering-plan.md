# Activation-Backed Observer Engineering Plan

## Goal

Build the next activation-backed signature/fidelity observer run as a staged, contract-first pipeline that can test whether activation-derived structural summaries add diagnostic signal beyond the current metadata-only OSTR/signature-fidelity surface.

The engineering target is not to prove SNO. The target is to create a reproducible path from existing outside-Git activation payloads to metadata-safe rows, baselines, comparisons, diagnostic neural observers, replay sensitivity, and claim-blocking gates.

## Boundary

In scope:

- metadata-only activation extraction report packaging;
- activation-backed row dataset contract and emitter;
- baseline observers over activation-backed rows;
- metadata-only versus activation-backed observer comparison;
- activation-backed MFKAN-style training contract and diagnostic runner;
- replay sensitivity, feature-family ablations, package validators, and local lab visibility;
- first structural-observability gate proposal for activation-backed observer signal;
- later model-family scale-up using the same contracts.

Out of scope:

- committing raw prompts, logits, hidden states, tensor values, behavior choices, distance matrices, metric arrays, model outputs, model weights, or W&B internals;
- claiming topology recovery, SNO validity, behavior alignment, arithmetic mechanisms, steering readiness, or production safety from any metadata package alone;
- replacing grouped split policies with random row splits;
- using MFKAN or any neural observer before simple baselines and negative controls exist;
- treating visualization as validation.

## Non-goals

- Do not optimize for a large architecture in this run.
- Do not add new model-family payload execution unless the activation-backed row and baseline surfaces validate first.
- Do not treat activation-backed aggregate rows as ground-truth latent geometry.
- Do not use report-package visibility as evidence escalation.
- Do not alter benchmark G1-G7 gate outcomes unless a dedicated gate evaluator is implemented and validated.

## Assumptions

- The current implemented chain is available: activation dataset manifest, activation extractor contract, activation extraction report, and lab index/dashboard support.
- Activation payloads remain outside Git and are accessed only by explicit commands.
- The first useful scientific test is incremental signal over metadata-only observer rows, not absolute neural-model performance.
- Small held-out surfaces and negative controls are acceptable early evidence if claim classification stays diagnostic.
- Failure reports are valid outputs and should be packageable.

## Evidence class

This plan is a **mixed-status engineering artifact**. Stages A1-A9 and A10a now have supported code, tests, validators, and command contracts in `docs/validation.md`; A10 lab-dashboard integration and actual cross-model payload execution remain planned. The implemented stages establish diagnostic plumbing, a claim-blocking gate, and a metadata-only family scale-up readiness report for activation-backed and activation-aligned observer experiments, but they do not assert that structural-observability evidence, topology recovery, surrogate quality, DSSM validity, or steering readiness has been established.

Implemented surfaces are only implemented when supported by code, tests, and command contracts in `docs/validation.md`.

## Current implemented substrate

The current activation-backed and activation-aligned chain has these implemented surfaces:

1. `sno.signature_fidelity_activation_dataset_manifest.v0` — metadata-only activation-backed dataset manifest boundary.
2. `sno.signature_fidelity_activation_extractor_contract.v0` — metadata-only extractor IO and safety contract.
3. `sno.signature_fidelity_activation_extraction_report.v0` — explicit outside-Git payload read command that emits aggregate summaries only.
4. `sno.signature_fidelity_activation_rows_contract.v0` and `sno.signature_fidelity_activation_rows.v0` — metadata-safe activation aggregate row contract and emitter.
5. activation-backed baseline observers, activation-vs-metadata comparisons, and comparison packages.
6. activation target-alignment, aligned-row, aligned-baseline, and aligned-comparison surfaces.
7. `sno.signature_fidelity_activation_aligned_training_contract.v0` — dry-run neural/diagnostic training contract.
8. `sno.signature_fidelity_activation_aligned_training_run.v0` — small diagnostic neural observer runner over aligned activation aggregate features.
9. aligned training comparison, comparison package, seed/hidden-unit sensitivity, and sensitivity package validators.
10. `sno.signature_fidelity_activation_observer_gate.v0` — conservative claim-blocking gate over A1-A8 observer surfaces.
11. `sno.signature_fidelity_activation_observer_family_scale_up.v0` — metadata-only family scale-up readiness report over model ladder metadata and activation observer gate reports.
12. local lab index/dashboard discovery for activation extraction reports and metadata-only observer artifacts.

These surfaces are plumbing and diagnostic observer metadata. They can test whether activation-aligned aggregate summaries predict repository-defined signature/fidelity labels under grouped split and negative-control discipline. They do not validate SNO, topology recovery, DSSM behavior, H1, H2, steering, or production readiness.

## Planning invariant

Every artifact must preserve its observer frame:

- model and checkpoint;
- layer or state index;
- token/state policy;
- prompt or concept family identifier;
- split role and leakage group policy;
- metric or feature family;
- source manifest IDs and artifact hashes;
- claim classification.

No geometry, score, model, or report is interpretable without that frame.

## Validation Trajectory Map

| Stage | Status | Deliverable | Evidence class | Decision gate |
| --- | --- | --- | --- | --- |
| A1 | Implemented | Activation extraction report package | metadata package | Can reviewers inspect report metadata without raw payload leakage? |
| A2 | Implemented | Activation-backed row dataset contract | row schema contract | Are row identity, feature families, labels, splits, and raw-payload exclusions machine-validated? |
| A3 | Implemented | Activation-backed row emitter | metadata-safe dataset | Can safe rows be emitted from extraction reports without raw tensor/vector rendering? |
| A4 | Implemented | Baseline observers | diagnostic baseline reports | Do simple baselines run on grouped splits and controls degrade? |
| A5 | Implemented | Metadata versus activation comparison | paired comparison package | Do activation-derived summaries add held-out signal over metadata-only rows under the same split policy? |
| A6 | Implemented | Activation-aligned training contract | dry-run neural contract | Are tensor shapes, labels, baselines, controls, calibration, and abstention defined before training? |
| A7 | Implemented | Activation-aligned diagnostic runner and comparison | neural diagnostic report/package | Does a small model beat simple baselines on held-out groups while controls fail? |
| A8 | Implemented | Activation-aligned sensitivity package | sensitivity package | Are results explicit across seeds and hidden units without hiding failed conditions? |
| A9 | Implemented | Structural-observability gate proposal | claim-blocking gate report | Can the pipeline pass or fail a conservative activation-backed observer-signal gate? |
| A10a | Implemented | Model-family scale-up readiness | family readiness report/package | Does the same contract expose model readiness, missing gates, and failed gates without hiding blockers? |
| A10b | Planned | Lab/dashboard family visibility and payload scale-up handoff | family comparison dashboard section | Can family readiness and failed gates remain visible before any cross-model payload execution? |

## Stage A1: Activation extraction report package

### Objective

Package `sno.signature_fidelity_activation_extraction_report.v0` into a reviewable bundle with JSON, Markdown, validation, manifest, file hashes, and raw-payload leak checks.

### Deliverables

- `ng-signature-fidelity-activation-extraction-report-package`
- `ng-validate-signature-fidelity-activation-extraction-report-package`
- package directory:
  - `report.json`
  - `report.md`
  - `validation.json`
  - `manifest.json`

### Acceptance criteria

- Source report validates before packaging.
- Manifest declares `raw_payload_content_packaged: false`.
- Markdown exposes report ID, source contract ID, source activation dataset manifest ID, feature families, summary row count, payload-boundary flags, artifact hash presence, limitations, and non-claims.
- Validator rejects missing files, invalid source report, unsafe claim class, missing limitations, raw payload markers, and claim-upgrade language.

### Tests

- valid package writes all files;
- package validator passes valid package;
- package validator rejects unsafe Markdown with raw payload markers;
- package validator rejects invalid source report;
- no raw file paths or payload filenames render in Markdown.

## Stage A2: Activation-backed row dataset contract

### Objective

Define the row schema before emitting rows.

### Deliverables

- `sno.signature_fidelity_activation_rows_contract.v0`
- `ng-signature-fidelity-activation-rows-contract`
- `ng-validate-signature-fidelity-activation-rows-contract`

### Row identity fields

- source activation extraction report ID;
- source extractor contract ID;
- source activation dataset manifest ID;
- benchmark ID;
- run manifest ID;
- split manifest ID;
- split role;
- model key;
- prompt set key;
- layer index;
- unit scope;
- feature family version.

### Feature family contract

Allowed feature families are aggregate summaries only:

- activation norm summary;
- activation centering summary;
- pairwise distance scalar summary;
- neighborhood-preservation summary;
- declared-edge distance summary;
- behavior aggregate summary;
- metric-bundle gate summary.

Raw feature vectors, tensor rows, behavior choices, matrix values, and prompt text are forbidden.

### Target boundary

Targets are diagnostic observer labels or fidelity classes. They are not latent geometry ground truth.

### Acceptance criteria

- Validator rejects raw tensor/vector fields.
- Validator rejects missing provenance fields.
- Validator rejects random row split policy.
- Validator requires feature-family coverage and target-boundary text.
- Contract can be built from a valid activation extraction report package.

## Stage A3: Activation-backed row emitter

### Objective

Emit metadata-safe rows from the activation extraction report or package.

### Deliverables

- `sno.signature_fidelity_activation_rows.v0`
- `ng-build-signature-fidelity-activation-rows`
- `ng-validate-signature-fidelity-activation-rows`

### Inputs

- activation rows contract;
- activation extraction report or package manifest.

The emitter should consume safe aggregate summaries, not raw payload files.

### Output

Rows with:

- deterministic row IDs;
- source provenance hash;
- leakage group ID;
- split role;
- feature-family values;
- diagnostic target;
- uncertainty and abstention metadata;
- claim classification.

### Acceptance criteria

- Row count matches report summaries.
- Feature families match contract.
- All rows have leakage groups.
- Validator rejects raw payload markers and vector/matrix values.
- Dataset package can be indexed without dashboard raw-marker failures.

## Stage A4: Baseline observers over activation-backed rows

### Objective

Establish simple baselines before any neural observer.

### Deliverables

- `ng-signature-fidelity-activation-baseline-observer`
- `ng-validate-signature-fidelity-activation-baseline-observer`
- optional package writer and validator.

### Required baselines

- majority class;
- scalar threshold over selected aggregate summaries;
- logistic or ridge classifier over aggregate features;
- nearest centroid;
- gradient-boosted trees only if rows are sufficient;
- abstention baseline using uncertainty or confidence thresholds.

### Required controls

- shuffled labels;
- randomized features;
- feature-family ablation;
- split-role permutation rejection;
- metadata-only baseline comparison.

### Metrics

- accuracy and macro-F1 for multiclass labels;
- AUROC/AUPRC for binary reductions where meaningful;
- Brier score and calibration bins for probability outputs;
- abstention coverage and selective risk;
- control degradation deltas.

### Acceptance criteria

- Grouped held-out split is used when split roles exist.
- Random row splits are rejected.
- Negative controls degrade.
- Failed baselines produce valid reports.

## Stage A5: Metadata-only versus activation-backed comparison

### Hypothesis

Activation-backed aggregate structural summaries contain diagnostic signal about signature/fidelity labels beyond metadata-only OSTR-derived rows.

### Deliverables

- `ng-signature-fidelity-activation-comparison`
- `ng-validate-signature-fidelity-activation-comparison`
- comparison package writer and validator.

### Required comparison

- same label space;
- same split-role policy;
- same evaluation roles;
- metadata-only baseline report;
- activation-backed baseline report;
- paired metric deltas;
- control deltas.

### Decision rule

Proceed to MFKAN only if activation-backed baselines improve over metadata-only baselines on held-out groups and controls degrade. If the activation-backed surface does not improve over metadata-only rows, pause neural observer work and inspect feature family construction.

## Stage A6: Activation-aligned training contract

### Objective

Declare tensor shapes, labels, baselines, controls, training plan, calibration plan, and abstention policy before neural training.

### Deliverables

- `sno.signature_fidelity_activation_aligned_training_contract.v0`
- `ng-signature-fidelity-activation-aligned-training-contract`
- `ng-validate-signature-fidelity-activation-aligned-training-contract`

### Acceptance criteria

- No training performed.
- Shapes and feature names are summaries only.
- Required baselines and controls are enumerated.
- Calibration and abstention plan exists.
- Validator rejects missing held-out split or leakage overlap.

## Stage A7: Activation-aligned diagnostic runner

### Objective

Train a small diagnostic observer over activation-aligned aggregate features.

### Model boundary

Use a small MLP or MFKAN-inspired additive basis classifier. Do not add a large model or graph neural architecture until baselines justify it.

### Deliverables

- `ng-signature-fidelity-activation-aligned-training-run`
- `ng-validate-signature-fidelity-activation-aligned-training-run`
- `ng-signature-fidelity-activation-aligned-training-comparison`
- `ng-validate-signature-fidelity-activation-aligned-training-comparison`
- comparison package writer and validator.

### Acceptance criteria

- Held-out grouped split evaluation.
- Baseline improvement reported.
- Negative controls degrade.
- Calibration and abstention summaries included.
- Report can fail without breaking package validation.

## Stage A8: Replay sensitivity and feature-family ablations

### Objective

Measure stability and dependency on feature families.

### Deliverables

- `ng-signature-fidelity-activation-aligned-training-sensitivity`
- `ng-validate-signature-fidelity-activation-aligned-training-sensitivity`
- `ng-signature-fidelity-activation-aligned-training-sensitivity-package`
- `ng-validate-signature-fidelity-activation-aligned-training-sensitivity-package`;
- lab index/dashboard discovery.

### Conditions

- multiple seeds;
- hidden units;
- epoch budgets;
- no behavior summaries;
- no pairwise distance summaries;
- no declared-edge summaries;
- no activation norm summaries;
- shuffled labels;
- randomized features.

### Acceptance criteria

- Condition table is explicit.
- Aggregate pass cannot hide failed conditions.
- Sensitivity package renders limitations and failed gates.

### Current implementation note

The current implemented A8 surface is the activation-aligned seed and hidden-unit sensitivity path:

- `ng-signature-fidelity-activation-aligned-training-sensitivity`;
- `ng-validate-signature-fidelity-activation-aligned-training-sensitivity`;
- `ng-signature-fidelity-activation-aligned-training-sensitivity-package`;
- `ng-validate-signature-fidelity-activation-aligned-training-sensitivity-package`.

Feature-family removal, epoch-budget replay, and cross-model replay remain future extensions. The implemented A8 package is sufficient to make failed seed/hidden-unit conditions visible before A9, but it is not sufficient for model-family scale-up or evidence escalation.

## Stage A9: Structural-observability gate proposal

### Objective

Implement the first conservative activation-backed observer-signal gate.

### Candidate gates

- G1 contract integrity;
- G2 grouped split isolation;
- G3 baseline improvement over metadata-only rows;
- G4 negative-control degradation;
- G5 calibration and abstention sanity;
- G6 replay sensitivity stability;
- G7 report completeness and claim boundary.

### Acceptance criteria

- Gate report can pass or fail.
- Failed gates block evidence escalation.
- Gate does not claim topology recovery or mechanism discovery.
- Gate report is packageable and visible in lab dashboard.

### Current implementation note

The implemented A9 surface is:

- `ng-signature-fidelity-activation-observer-gate`;
- `ng-validate-signature-fidelity-activation-observer-gate`;
- `ng-signature-fidelity-activation-observer-gate-package`;
- `ng-validate-signature-fidelity-activation-observer-gate-package`.

It gates contract integrity, grouped split isolation, metadata-to-activation baseline improvement, negative-control readiness, calibration/abstention presence, sensitivity stability, and report claim boundary. A passing gate permits only the next engineering slice. It does not establish SNO, topology recovery, DSSM truth, or steering readiness.

## Stage A10: Model-family scale-up

### Objective

Apply the same activation-backed observer pipeline across available Pythia-family payloads and later compatible model families.

### Deliverables

- family comparison package;
- model-card summaries;
- dashboard sections;
- missing-payload and failed-gate visibility.

### Acceptance criteria

- Same row and observer contracts across model scale.
- Missing payloads remain explicit.
- Failed gates remain visible.
- No model-family overclaim.

### Current implementation note

The implemented A10a surface is metadata-only family scale-up readiness:

- `ng-signature-fidelity-activation-observer-family-scale-up`;
- `ng-validate-signature-fidelity-activation-observer-family-scale-up`;
- `ng-signature-fidelity-activation-observer-family-scale-up-package`;
- `ng-validate-signature-fidelity-activation-observer-family-scale-up-package`.

It reads a model ladder plan plus activation observer gate reports keyed by model, then preserves runner readiness, cache/snapshot presence, missing gate blockers, failed gate blockers, and ready-for-scale-up rows. It does not execute cross-model payloads, train observers, recompute gates, or validate cross-model SNO.

## Data and representation contracts

### Source artifacts

Source artifacts must be referenced through manifests and hashes. Reports may contain artifact hash presence and manifest IDs. Reports must not contain local raw payload paths, tensor values, behavior choices, or matrix values.

### Row leakage policy

Rows must preserve leakage groups. Valid group keys include source report lineage, model key, prompt family, frame policy, split manifest, and feature family version. Random row splits are invalid for evidence-facing comparisons.

### Label policy

Labels are diagnostic observer labels. They may derive from OSTR statuses, fidelity classes, gate outcomes, or failure taxonomy. They are not ground-truth latent geometry states.

## Baseline and control policy

Every observer report must include at least one naive baseline and at least one negative control. Neural observers must not be interpreted without:

- majority or prevalence baseline;
- scalar or linear baseline;
- nearest-centroid or kNN baseline where meaningful;
- shuffled-label control;
- randomized-feature control;
- feature-family ablation.

## Calibration and abstention policy

Any probabilistic observer must report calibration summaries and abstention policy before decision use. Calibration outputs should be treated as diagnostic summaries unless separately validated.

## Report and package requirements

Each new report surface must provide:

- schema version;
- evidence class;
- claim classification;
- source manifest IDs;
- source report/package IDs;
- feature family versions;
- split policy;
- limitations;
- failure taxonomy where relevant;
- validator;
- package writer if the artifact is reviewer-facing.

Each package must include:

- `manifest.json`;
- source report JSON;
- Markdown summary;
- validation report;
- file hashes;
- `raw_payload_content_packaged: false`;
- explicit non-claims.

## Validation path

Minimum validation for each stage:

```sh
uv run pytest tests/test_signature_fidelity_activation_extraction_report.py -q
uv run pytest -q
uv run ng-validate-prompt-set --all
```

Additional validation:

- exact CLI build and validate commands added to `docs/validation.md`;
- raw-payload marker rejection tests;
- source-ID drift tests;
- split leakage tests where rows or training are involved;
- dashboard/package validation when local lab visibility changes;
- unfinished-marker and credential hygiene review.

## External method anchors to audit before public claims

The engineering plan should keep these as citation placeholders until `docs/evidence-map.md` is audited for the exact claims used:

- calibration and selective prediction: Guo et al. on neural calibration; Geifman and El-Yaniv on selective classification; Platt scaling lineage;
- grouped leakage and neural decoding validation: grouped or nested cross-validation, cluster-aware permutation tests, and neural-decoder validation references;
- baseline-first surrogate modeling: standard linear/ridge/logistic baselines, tree/boosting baselines, and surrogate-modeling texts;
- representation and activation geometry: TCAV, sparse autoencoder/superposition literature, linear representation hypothesis, activation steering and representation engineering;
- topology and geometry: Isomap, diffusion maps, persistent homology, Mapper, UMAP as visualization/projection with caveats;
- probability geometry: Hellinger, Bhattacharyya, Fisher information geometry, KL divergence;
- steering reliability: activation engineering and steering brittleness papers;
- causal abstraction: causal-abstraction references as distinction anchors, not as claims reproduced here.

## Internal anchors

Use these repo artifacts as the internal source of truth:

- `docs/research-charter.md` for thesis, claim discipline, and non-claims;
- `docs/formal-framework.md` for observer-frame and metric definitions;
- `docs/evidence-map.md` for citation safety and evidence classes;
- `docs/experiment-plan.md` for the Validation Trajectory Map;
- `docs/plans/experiment-engineering-plan.md` for experiment structure, baselines, and failure handling;
- `docs/plans/local-lab-dashboard-plan.md` for metadata-only lab visibility;
- `docs/validation.md` for implemented command contracts;
- `docs/repo-hygiene-and-private-artifact-policy.md` for raw-payload and Git hygiene policy;
- `protocols/benchmark_contracts/` for split, gate, run, artifact, and report contracts;
- `protocols/prompt_sets/` for public fixture surfaces and structure metadata.

## Risks and controls

| Risk | Control |
| --- | --- |
| Raw payload leakage | Validators reject payload markers; packages render hashes/booleans only. |
| Temporal or group leakage | Grouped split policy is required before evidence-facing comparisons. |
| Baseline bypass | Neural stages are blocked until simple baselines and controls exist. |
| Metric overfitting | Feature-family ablations and replay sensitivity are required. |
| Claim escalation | Evidence class and claim classification remain explicit in every artifact. |
| Small data overinterpretation | Failed and underpowered conditions remain valid report outputs. |
| Dashboard overclaim | Lab index/dashboard/report-package surfaces remain metadata-only. |
| Topology overclaim | Threshold/rank diagnostics are not persistent homology or topology recovery unless a dedicated PH method is implemented. |

## Rollback

Each stage should be revertible independently:

- contracts before emitters;
- emitters before observers;
- baselines before neural runners;
- reports before packages;
- packages before lab dashboard discovery;
- gate proposals before model-family scale-up.

Rollback is a Git revert for a single stage commit group. If a stage produced outside-Git reports, preserve failed reports as diagnostic artifacts unless they contain raw-payload leaks.

## Immediate next slice

Implement Stage A10b: local lab discovery and dashboard/report-package visibility for activation observer gate and family scale-up packages.

Expected commits:

1. lab-index discovery for A9 gate and A10 family scale-up reports/packages;
2. dashboard/model-card sections that expose missing gates and failed gates;
3. report-package validation updates and validation documentation.

Completion requires the lab surfaces to preserve per-model missing-payload, missing-gate, and failed-gate visibility, pass full tests and prompt-set validation, pass raw-marker hygiene checks, and avoid claim escalation.
