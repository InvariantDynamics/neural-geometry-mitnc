# Validation

## Current repo state

This repository now has a broad executable validation surface for contract checks,
synthetic controls, prompt-set fixtures, smoke-suite specs, report-package
hygiene, cyclic/SAT diagnostics, signature/fidelity observer diagnostics, and
activation-aligned observer gates. Exploratory scripts, local setup drafts, and
contract prototypes may also exist, but a result is supported only when it is
covered by the commands below or by a future validator added to this ledger.

## Supported Python validation

For repeatable local validation, use the staged wrapper while keeping this file as the canonical command registry:

```sh
uv run python scripts/validate_stage.py --list
uv run python scripts/validate_stage.py docs
uv run python scripts/validate_stage.py activation-observer
uv run python scripts/validate_stage.py prompt-fixtures
uv run python scripts/validate_stage.py synthetic
uv run python scripts/validate_stage.py core
uv run python scripts/validate_stage.py no-model
```

The wrapper runs named subsets of the commands and checks below. It does not replace this validation ledger, does not run model inference unless a future stage explicitly says so, and defaults to the docs hygiene stage when no stage is provided.

> SME update note — The supported command set now includes an implemented cyclic tomology diagnostic chain: `ng-diagnose-cyclic-abstraction-decomposition` → `ng-cyclic-tomography-atlas` → `ng-cyclic-tomology-layer-profile` → `ng-cyclic-tomology-pattern-catalog` → `ng-cyclic-tomology-transition-matrix` → `ng-cyclic-tomology-open-registry` → `ng-build-signature-fidelity-dataset` → `ng-assign-signature-fidelity-splits` → `ng-signature-fidelity-baseline-observer`, with report-package and validation commands for each tomology surface where applicable. These commands validate diagnostic metadata contracts and report-package hygiene; they do not validate SNO, topology recovery on activations, behavior alignment, H1/H2, arithmetic mechanisms, steering safety, neural surrogate observer quality, calibration, or production readiness.

> ML/AI SME validation note — The split-assignment command assigns deterministic grouped split roles by leakage group before baseline observation. The synthetic signature/fidelity dataset command emits a metadata-only positive/control fixture with balanced OSTR-style diagnostic labels and intentionally separable metadata features for plumbing validation; it is not activation evidence or benchmark evidence. The baseline observer command emits metadata-only majority-class, scalar-threshold, and nearest-centroid metadata baselines over OSTR/signature/fidelity rows plus deterministic shuffled-label and randomized-feature negative controls. It also reports heuristic confidence, reliability bands, and multiclass Brier-style diagnostics for scalar-threshold and nearest-centroid baselines; these are not calibrated probabilities. The point-field observer command emits a metadata-only kNN density/component diagnostic over signature/fidelity feature space; it treats clumps as candidate observer-frame signals, not mechanisms. The MFKAN-surrogate command emits a metadata-only MFKAN-inspired additive basis/ridge diagnostic and can include point-field descriptors plus a rotated-descriptor control to exercise the future surrogate observer contract before a neural MFKAN exists. The MFKAN training-contract command emits only the planned tensor/model/training contract for a future neural runner, including grouped split isolation, feature/label shape summaries, required baselines, controls, and raw-payload exclusion. The MFKAN training-run command trains a small diagnostic PyTorch basis classifier over metadata-derived signature/fidelity features and reports only aggregate training/evaluation/control summaries; it does not render weights, raw rows, or raw feature vectors. The MFKAN training-comparison command compares the neural diagnostic runner to scalar, centroid, metadata-ridge, and point-field-ridge baselines and records a local diagnostic gate for baseline improvement and shuffled-label control degradation. It does not calibrate or certify a neural surrogate observer; the synthetic, nearest-centroid, point-field, MFKAN-inspired, training-contract, training-run, and training-comparison surfaces are metadata diagnostics only. Future learned-observer validation should add calibrated baseline comparison, larger grouped held-out evaluation, negative-control degradation requirements, and raw-payload exclusion before any MFKAN or richer DSSM observer is considered.

> Activation-backed baseline observer note — `ng-signature-fidelity-activation-baseline-observer` runs simple metadata-safe baselines over activation aggregate rows before any neural observer: majority class, scalar threshold over aggregate summary coverage, one-vs-rest linear ridge, nearest centroid, and an uncertainty-declared abstention policy. It also emits shuffled-label, randomized-feature, feature-family ablation, split-role permutation rejection, and A5-deferred metadata-comparison controls. These reports remain diagnostic aggregate-summary evidence only; they do not validate SNO, topology recovery, behavior alignment, neural surrogate quality, steering, or production readiness.

> Activation comparison note — `ng-signature-fidelity-activation-comparison` compares metadata-only and activation-backed baseline observer reports only at the aggregate metric/report level. It explicitly blocks improvement deltas when target label spaces differ, which is the expected boundary between OSTR-derived signature/fidelity labels and activation-row diagnostic readiness labels until a shared target definition exists. The package commands preserve that blocked comparison as a valid diagnostic outcome, not as evidence of activation-backed superiority.

> Activation target-alignment note — `ng-signature-fidelity-activation-target-alignment` declares the shared-target precondition before A6. It verifies that current activation readiness labels are not signature/fidelity labels, blocks A6 neural training until activation rows are re-emitted or otherwise aligned to the shared diagnostic target space, and preserves the original readiness target as auxiliary diagnostic context only.

> Aligned activation baseline observer note — `ng-signature-fidelity-activation-aligned-baseline-observer` runs deterministic aggregate-feature baselines over aligned activation rows after metadata signature/fidelity labels have been transferred onto the activation-row substrate. It emits majority-class, one-vs-rest linear ridge, nearest-centroid, and abstention baselines plus shuffled-label, randomized-feature, feature-family ablation, split-role permutation rejection, and required metadata-only comparison controls. A6 neural/MFKAN escalation remains blocked until aligned activation baselines are compared against metadata-only baselines under grouped splits and negative controls.

> Research SME citation-validation note — Citation validation is currently manual. Before any public manuscript or research package, add a citation table review that records source title, authors, year, venue, URL/DOI/arXiv ID, evidence class, exact repo claim supported, upstream dependency notes, access date, and independent verification status. This is separate from code validation and should not be treated as complete because a source appears in `docs/evidence-map.md`.

> Canonical SNO Metrics v0 note — Synthetic metric reports now emit a canonical metric namespace for `PSE` / `PS` / `SO` / `LGD` / `LGDisc`. The contract validates metric directionality, derived-score consistency, positive synthetic fixtures, report-package propagation, and the destructive-projection negative control through `uv run pytest tests/test_metric_reports.py -q`, `ng-synthetic-metric-report`, `ng-synthetic-report-package`, `ng-validate-report-package`, `ng-synthetic-sensitivity-report-package`, and `ng-validate-sensitivity-report-package`. The model-facing adapter contract is validated with `uv run pytest tests/test_sno_metric_adapter.py -q` and `uv run ng-validate-sno-metric-adapter --adapter tests/fixtures/sno_metric_adapter/valid_model_facing_adapter_v0.json`; it accepts aggregate summaries and artifact references only, rejects raw payload fields, and remains contract evidence only. The cyclic bridge/package path is validated with `uv run pytest tests/test_cyclic_sno_metric_bridge.py tests/test_cyclic_sno_metric_adapter_package.py -q`, `uv run ng-build-sno-metric-adapter-from-cyclic --cyclic-summary tests/fixtures/sno_metric_adapter/cyclic_bridge_source_v0.json --metric-bundle-manifest tests/fixtures/sno_metric_adapter/cyclic_metric_bundle_manifest_v0.json --prompt-set-id weekdays_v0 --output /tmp/ng-cyclic-sno-metric-adapter.json`, `uv run ng-cyclic-sno-metric-adapter-package --metric-bundle tests/fixtures/sno_metric_adapter/cyclic_bridge_source_v0.json --metric-bundle-manifest tests/fixtures/sno_metric_adapter/cyclic_metric_bundle_manifest_v0.json --prompt-set weekdays_v0 --output-dir /tmp/ng-cyclic-sno-metric-adapter-package`, and `uv run ng-validate-cyclic-sno-metric-adapter-package --package-dir /tmp/ng-cyclic-sno-metric-adapter-package`; it converts aggregate cyclic metric-bundle distance summaries plus a metadata-only metric-bundle manifest into validated adapter files and an index without embedding raw matrices, prompts, activations, logits, tensors, or model outputs. This does not establish SNO validity on model activations, topology recovery in open models, H1/H2, behavior alignment, or steering.

> Stage 0A conformance note — `sno.formal_metrics.v1` has a machine-readable crosswalk against the frozen `sno.canonical_metrics.v0` proxy semantics. The crosswalk does not rewrite historical values or upgrade their evidence class. Validator CLIs that previously returned process success after emitting `valid=false` now share a fail-closed JSON result contract, with subprocess coverage. The lineage audit is metadata-only: audit validity means the report is internally consistent, not that a payload is eligible for scientific adjudication. The 2026-07-13 read-only audit found eight payloads, eight distinct derived legacy lineage slots, one reused-manifest collision group, and zero payloads eligible for retrospective gating.

Stage 0A exact command set:

```sh
uv run pytest tests/test_cli_validation.py tests/test_metric_semantics.py tests/test_artifact_lineage.py -q
uv run ng-sno-metric-crosswalk --repo-root . --output /tmp/ng-stage0a-metric-semantics/crosswalk.json
uv run ng-validate-sno-metric-crosswalk --crosswalk /tmp/ng-stage0a-metric-semantics/crosswalk.json
uv run ng-validate-artifact-lineage --lineage tests/fixtures/governance/valid_artifact_lineage_v1.json
uv run ng-audit-lab-lineage --repo-root . --scan-root "$NG_LAB_ROOT" --output /tmp/ng-stage0-lineage-audit/lineage_audit.json
uv run ng-validate-lab-lineage-audit --audit /tmp/ng-stage0-lineage-audit/lineage_audit.json
uv run ng-validate-project-governance --repo-root .
```

> Stage 0B governance note — The project now has two machine-readable governance contracts. The maturity ledger is a claim-blocking, non-exhaustive snapshot of major software, measurement, experiment, evidence, product, and deferred-branch surfaces. The executable-surface registry hashes and imports all package entry points, requires every registered command to appear exactly in this canonical command ledger, and classifies tracked executable-like files as supported, reference-only, or archived. Reference-only and archived surfaces are not authorized invocation paths. The registry distinguishes read-only dual-Mac bootstrap planning from mutation-capable bootstrap execution. Neither a valid ledger nor a valid registry upgrades an experiment or measurement evidence class.

Stage 0B exact command set:

```sh
uv run pytest tests/test_project_governance.py tests/test_validate_stage.py -q
uv run ng-validate-project-governance --repo-root .
uv run python scripts/validate_stage.py docs
uv run python scripts/validate_stage.py no-model
```

The CI workflow runs the no-model path in an offline environment and performs a
separate pinned repository-history secret scan. The Stage 0 remote gate was
satisfied on 2026-07-13 by pull request `#1`, Actions run `29291909131`, at
reviewed SHA `27973e6`; both required jobs passed.
Validate the GitHub Actions context and workflow schema before pushing changes
with `go run github.com/rhysd/actionlint/cmd/actionlint@v1.7.12 .github/workflows/ci.yml`.

> Stage 0C metric and lineage closure note — The isolated
> `sno.formal_metrics.v1` contract implements `PSE_v1`, `PS_v1`, multiplicative
> `SO_v1`, `LGD_v1`, and directional-variance `LGDisc_v1` with separate
> intrinsic/frame units, bound calculation supports, derived perturbation
> scores, and complete fail-closed report recomputation. Its topology component
> consumes an ID/hash-bound external adapter attestation; the validator does not
> load or validate that source report. This establishes
> software semantics and deterministic reference behavior only. It does not
> scientifically validate the metrics, convert v0 values, or authorize
> model-facing claims. The exact-coverage legacy disposition registry binds all
> eight audited payloads to lineage, identity, artifact-set, and disposition
> subject hashes. All eight are quarantined as exploratory-only, none is
> authorized for retrospective gating or family aggregation, and the 6.9B
> failed-gate payload remains a claim-blocked historical regression reference.
> A new or changed payload reopens the lineage condition until the registry is
> superseded. The pure retrospective module path is also importable without
> Torch, Transformers, or any site packages.

Stage 0C exact command set:

```sh
uv run pytest tests/test_formal_metrics.py tests/test_metric_semantics.py tests/test_artifact_lineage.py tests/test_lineage_disposition.py tests/test_runtime_boundary.py -q
uv run ng-validate-formal-sno-metrics --protocol protocols/metric_contracts/sno_formal_metrics_v1.json --report tests/fixtures/formal_metrics/valid_reference_v1.json
uv run ng-audit-lab-lineage --repo-root . --scan-root "$NG_LAB_ROOT" --output /tmp/ng-stage0-lineage-audit/lineage_audit.json
uv run ng-validate-lab-lineage-audit --audit /tmp/ng-stage0-lineage-audit/lineage_audit.json
uv run ng-validate-lab-lineage-disposition --audit /tmp/ng-stage0-lineage-audit/lineage_audit.json --disposition protocols/governance/pythia_cyclic_legacy_disposition_v1.json
uv run pytest tests/test_runtime_boundary.py -q
uv run ng-validate-project-governance --repo-root .
uv run python scripts/validate_stage.py no-model
```

The local metric, lineage, runtime, governance, documentation, and no-model
gates were closed without inference. Both required remote workflow jobs also
passed at reviewed SHA `27973e6`, so Stage 1 is formally unblocked. This
control-plane result does not upgrade metric or model evidence.

> Stage 1 retrospective closure note — The exact family disposition matrix
> binds a fresh eight-payload metadata audit, the frozen Stage 0C disposition
> registry, and the hash-pinned historical Pythia 6.9B gate report. All eight
> legacy payloads remain exploratory-only quarantines and are excluded from
> retrospective gating, family aggregation, and scientific claims. Seven retain
> manifest-ID collisions. Gate results for seven payloads are explicitly
> `NOT_EVALUATED_QUARANTINED`; no gate recomputation is inferred. The sole
> available historical report remains a failed, claim-blocked 6.9B regression
> reference with G3 and G5 visible. The Stage 1 reporting path disables artifact
> traversal and W&B enumeration and reads only the explicit matrix plus repo
> contracts. This closes the local retrospective subject set by exclusion; it
> does not establish confirmatory provenance or authorize a family conclusion.

Stage 1 local exact command set:

```sh
source scripts/env-neural-geometry.sh
: "${NG_LAB_ROOT:?source scripts/env-neural-geometry.sh before Stage 1 validation}"
uv run pytest tests/test_artifact_lineage.py tests/test_lineage_disposition.py tests/test_lab_index.py tests/test_runtime_boundary.py tests/test_project_governance.py -q
uv run ng-audit-lab-lineage --repo-root . --scan-root "${NG_LAB_ROOT:?}" --output /tmp/ng-stage1-lineage-audit/lineage_audit.json
uv run ng-validate-lab-lineage-audit --audit /tmp/ng-stage1-lineage-audit/lineage_audit.json
uv run ng-validate-lab-lineage-disposition \
  --audit /tmp/ng-stage1-lineage-audit/lineage_audit.json \
  --disposition protocols/governance/pythia_cyclic_legacy_disposition_v1.json \
  --family-matrix protocols/governance/pythia_cyclic_family_disposition_matrix_v1.json \
  --historical-gate-report "${NG_LAB_ROOT:?}/reports/pythia6_9b-counterfactual/gate_report.json"
uv run ng-index-lab \
  --repo-root . \
  --family-disposition-matrix protocols/governance/pythia_cyclic_family_disposition_matrix_v1.json \
  --no-artifact-scan \
  --output /tmp/ng-stage1-reporting/lab_index.json
uv run ng-lab-dashboard \
  --index /tmp/ng-stage1-reporting/lab_index.json \
  --output /tmp/ng-stage1-reporting/dashboard.html
uv run ng-validate-lab-dashboard \
  --dashboard /tmp/ng-stage1-reporting/dashboard.html \
  --index /tmp/ng-stage1-reporting/lab_index.json
STAGE1_REPORT_DIR="$(mktemp -d /tmp/ng-stage1-report-package.XXXXXX)"
uv run ng-lab-report-package \
  --repo-root . \
  --family-disposition-matrix protocols/governance/pythia_cyclic_family_disposition_matrix_v1.json \
  --no-artifact-scan \
  --model-key pythia70m \
  --model-key pythia160m \
  --model-key pythia410m \
  --model-key pythia1b \
  --model-key pythia1_4b \
  --model-key pythia2_8b \
  --model-key pythia6_9b \
  --model-key pythia12b \
  --output-dir "$STAGE1_REPORT_DIR"
uv run ng-validate-lab-report-package --report-dir "$STAGE1_REPORT_DIR"
uv run ng-validate-project-governance --repo-root .
uv run python scripts/validate_stage.py no-model
```

Formal Stage 1 acceptance is recorded on full commit
`111bcd6fa29afacee262c7c16660f946c1c614ee`. GitHub Actions run `29432773456`
completed both `Offline quality and governance` and `Repository history secret
scan` successfully on that exact SHA. The maturity ledger therefore records the
slice as implemented, validated, executed, and gated. This remote attestation
closes the control-plane acceptance boundary only; all eight legacy payloads
remain excluded and no scientific evidence class changes.

> Stage 2A preregistration note — The known-geometry measurement protocol is a
> contract-only leakage firewall. It freezes the initial stochastic line/cycle
> pilot, the declared later family universe, matched preserving and destructive
> controls, a no-geometry rejection, mandatory out-of-library abstention,
> disjoint metric-training/calibration/primary/replication seed namespaces,
> formal-v1 metric binding, calibration-only scale and threshold selection,
> latent-instance resampling, truth/target isolation, matched latent/nuisance
> digests, control-role recognition bypass without expected-label injection, a
> pre-calibration analysis
> specification, a required artifact digest chain, outside-Git artifact policy,
> and failure preservation. It selects no numeric threshold, generates
> no fixture, runs no inference, and authorizes no primary or replication
> execution.

Stage 2A exact command set:

```sh
uv run pytest tests/test_known_geometry_protocol.py tests/test_formal_metrics.py tests/test_cli_validation.py tests/test_project_governance.py tests/test_validate_stage.py -q
uv run ng-validate-known-geometry-protocol \
  --protocol protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json \
  --formal-metric-protocol protocols/metric_contracts/sno_formal_metrics_v1.json
uv run python scripts/validate_stage.py known-geometry-contract
uv run ng-validate-project-governance --repo-root .
uv run python scripts/validate_stage.py no-model
```

Passing these commands validates the frozen preregistration software contract;
it is not known-geometry measurement evidence. Stage 2B is a separately
validated stochastic generator and provenance-firewall path that must prove
semantic seed variation and target-leakage isolation. Stage 2C then freezes a
pre-calibration analysis specification before calibration payloads are read.
Stage 2D then freezes the calibration-lock artifact. Neither held-out primary
nor replication results may be observed before all three boundaries close.

> Stage 2B generator-validation note — The deterministic generator materializes
> the six frozen Stage 2A conditions across all four split roles and both seeds
> in memory. It checks byte-identical regeneration for identical inputs,
> semantic rather than identifier-only changes across latent seeds, matched
> latent/nuisance bindings for preserving and destructive controls, exact
> split/condition coverage, and an observer adapter that receives only the
> observed frame. The persisted package contains digests and validation metadata
> only; coordinates, latent truth, scoring targets, observed frames, metric
> values, thresholds, and model outputs are not persisted.

Stage 2B exact command set:

```sh
uv run pytest tests/test_known_geometry_generator.py tests/test_known_geometry_protocol.py tests/test_project_governance.py tests/test_validate_stage.py -q
uv run ng-validate-known-geometry-generator-validation \
  --repo-root . \
  --protocol protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json \
  --formal-metric-protocol protocols/metric_contracts/sno_formal_metrics_v1.json
STAGE2B_REPORT_DIR="$(mktemp -d /tmp/ng-known-geometry-generator-validation.XXXXXX)"
uv run ng-build-known-geometry-generator-validation \
  --repo-root . \
  --protocol protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json \
  --formal-metric-protocol protocols/metric_contracts/sno_formal_metrics_v1.json \
  --output-dir "$STAGE2B_REPORT_DIR"
uv run ng-validate-known-geometry-generator-validation \
  --repo-root . \
  --protocol protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json \
  --formal-metric-protocol protocols/metric_contracts/sno_formal_metrics_v1.json \
  --report-dir "$STAGE2B_REPORT_DIR"
uv run python scripts/validate_stage.py known-geometry-generator
uv run ng-validate-project-governance --repo-root .
uv run python scripts/validate_stage.py no-model
```

Passing Stage 2B establishes generator reproducibility, coverage, matched
control provenance, and target-isolation software behavior only. It does not
select an observer, metric, estimator, threshold, scale, interval method, or
calibration lock, and it does not authorize reading primary or replication
results. The separately frozen Stage 2C contract below supersedes this next-step
marker; Stage 2D calibration locking remains blocked.

> Stage 2C pre-calibration analysis-specification note — The committed contract
> binds the canonical Stage 2A protocol and deterministic Stage 2B generator
> validation by ID and canonical SHA-256. It freezes `PS_v1` as the smallest
> primary distance-preservation endpoint, `PSE_v1` as its companion audit
> metric, one condition-invariant global threshold, calibration-only candidate
> selection, exact control constraints, deterministic conservative tie-breaking,
> fail-closed missingness and leakage behavior, and separate primary and
> replication uncertainty. The interval is a 95% family-stratified percentile
> cluster bootstrap with 10,000 deterministic resamples over latent fixture
> instance seeds; matched conditions remain inside each resampled cluster.

Stage 2C exact command set:

```sh
uv run pytest tests/test_known_geometry_analysis_spec.py tests/test_known_geometry_generator.py tests/test_known_geometry_protocol.py tests/test_project_governance.py tests/test_validate_stage.py -q
uv run ng-validate-known-geometry-analysis-spec \
  --repo-root . \
  --analysis-spec protocols/measurement_contracts/known_geometry_analysis_spec_v1.json \
  --protocol protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json \
  --formal-metric-protocol protocols/metric_contracts/sno_formal_metrics_v1.json
uv run python scripts/validate_stage.py known-geometry-analysis-spec
uv run ng-validate-project-governance --repo-root .
uv run python scripts/validate_stage.py no-model
```

Passing Stage 2C closes the contract prerequisite for a separately implemented
Stage 2D calibration-lock slice. It does not itself read calibration values,
select a numeric threshold or scale, create a calibration lock, execute primary
or replication evaluation, or support a model-facing or scientific claim.

> Stage 2D calibration-lock note — The deterministic calibration path reads only
> `CALIBRATION`-role fixtures after validating the frozen Stage 2A protocol,
> Stage 2B generator report, and Stage 2C analysis-specification digests. Scale
> fitting uses latent index `0` and the two preserving controls only; threshold
> selection uses disjoint latent index `1` across all six conditions. The
> observer receives only the observed frame, freezes its point-ID-bound distance
> vector before the scorer sees the target matrix, and persists only support
> hashes, metric summaries, and candidate decisions. The selected `PS_v1` scale
> is `0.993041401022`; the selected global threshold is `0.956320231636`. Exactly
> one of seven candidates satisfies all preserving, destructive, no-geometry,
> and out-of-library abstention constraints.

Stage 2D exact command set:

```sh
uv run pytest tests/test_known_geometry_calibration_lock.py tests/test_known_geometry_analysis_spec.py tests/test_known_geometry_generator.py tests/test_known_geometry_protocol.py tests/test_formal_metrics.py tests/test_project_governance.py tests/test_validate_stage.py -q
uv run ng-validate-known-geometry-calibration-lock \
  --repo-root . \
  --analysis-spec protocols/measurement_contracts/known_geometry_analysis_spec_v1.json \
  --protocol protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json \
  --formal-metric-protocol protocols/metric_contracts/sno_formal_metrics_v1.json
STAGE2D_REPORT_DIR="$(mktemp -d /tmp/ng-known-geometry-calibration-lock.XXXXXX)"
uv run ng-build-known-geometry-calibration-lock \
  --repo-root . \
  --analysis-spec protocols/measurement_contracts/known_geometry_analysis_spec_v1.json \
  --protocol protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json \
  --formal-metric-protocol protocols/metric_contracts/sno_formal_metrics_v1.json \
  --output-dir "$STAGE2D_REPORT_DIR"
uv run ng-validate-known-geometry-calibration-lock \
  --repo-root . \
  --analysis-spec protocols/measurement_contracts/known_geometry_analysis_spec_v1.json \
  --protocol protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json \
  --formal-metric-protocol protocols/metric_contracts/sno_formal_metrics_v1.json \
  --report-dir "$STAGE2D_REPORT_DIR"
uv run python scripts/validate_stage.py known-geometry-calibration-lock
uv run ng-validate-project-governance --repo-root .
uv run python scripts/validate_stage.py no-model
```

Passing Stage 2D closes the calibration-lock prerequisite only. It authorizes
planning the one-shot held-out primary slice against this unchanged lock, but no
primary or replication instance has been generated or scored here. Primary
feedback must not alter this lock; replication remains a later, separate gate.
This calibration result is not model inference or scientific evidence.

> Stage 2E one-shot primary-evaluation note — The evaluator is frozen and tested
> entirely on `METRIC_TRAINING` support before the held-out boundary opens. The
> production writer requires `--authorize-one-shot-primary-evaluation`, reads
> both preregistered primary latent indices across all six conditions exactly
> once, applies the unchanged Stage 2D scale and global threshold, and preserves
> either pass or failure in an exact two-file package outside Git. It estimates
> preserving recall, destructive/no-geometry rejection recall, balanced
> accuracy, and out-of-library abstention with the preregistered 10,000-resample
> family-stratified latent-instance cluster bootstrap. Package validation
> recomputes decisions, summaries, controls, and intervals from persisted metric
> summaries; it does not regenerate or rescore primary fixtures.

Stage 2E exact command set:

```sh
uv run pytest tests/test_known_geometry_primary_evaluation.py tests/test_known_geometry_calibration_lock.py tests/test_known_geometry_analysis_spec.py tests/test_known_geometry_generator.py tests/test_known_geometry_protocol.py tests/test_formal_metrics.py tests/test_project_governance.py tests/test_validate_stage.py -q
uv run ng-validate-known-geometry-primary-evaluation \
  --repo-root . \
  --analysis-spec protocols/measurement_contracts/known_geometry_analysis_spec_v1.json \
  --protocol protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json \
  --formal-metric-protocol protocols/metric_contracts/sno_formal_metrics_v1.json
STAGE2E_REPORT_DIR="$(mktemp -d /tmp/ng-known-geometry-primary-evaluation.XXXXXX)"
uv run ng-build-known-geometry-primary-evaluation \
  --repo-root . \
  --analysis-spec protocols/measurement_contracts/known_geometry_analysis_spec_v1.json \
  --protocol protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json \
  --formal-metric-protocol protocols/metric_contracts/sno_formal_metrics_v1.json \
  --calibration-lock /outside-git/calibration_lock.json \
  --output-dir "$STAGE2E_REPORT_DIR" \
  --authorize-one-shot-primary-evaluation
uv run ng-validate-known-geometry-primary-evaluation \
  --repo-root . \
  --analysis-spec protocols/measurement_contracts/known_geometry_analysis_spec_v1.json \
  --protocol protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json \
  --formal-metric-protocol protocols/metric_contracts/sno_formal_metrics_v1.json \
  --calibration-lock /outside-git/calibration_lock.json \
  --report-dir "$STAGE2E_REPORT_DIR"
uv run python scripts/validate_stage.py known-geometry-primary-evaluator
uv run ng-validate-project-governance --repo-root .
uv run python scripts/validate_stage.py no-model
```

The build command is not a retryable validation command: it is the one-shot
held-out read. A failed execution is preserved without tuning, imputation, or a
second primary run. A passing result closes only the synthetic held-out primary
gate and may authorize planning the separately seeded replication slice. It
does not establish replication, model-facing metric validity, topology or
mechanistic recovery, behavior alignment, steering safety, or a scientific
claim. The frozen contract contains no separately specified rank-only numeric
decision endpoint; the preregistered no-geometry condition remains the executed
seeded negative control, and no post hoc rank-only endpoint is invented here.

The recorded Stage 2E execution completed once and produced valid
`FAIL_CONTROLS` negative evidence. Eleven of twelve condition decisions matched.
The sole miss was preserving control `line_identity`, latent index `0`:
`PS_v1 = 0.948257770161` fell below the frozen threshold
`0.956320231636` and was classified `REJECT`. The other line identity instance,
both cycle identity instances, all destructive controls, both no-geometry
controls, and both out-of-library abstentions matched their preregistered
decisions. Point estimates were preserving recall `0.75` (95% clustered
bootstrap interval `[0.5, 1.0]`), reject recall `1.0` (`[1.0, 1.0]`), balanced
accuracy `0.875` (`[0.75, 1.0]`), and out-of-library abstention `1.0`
(`[1.0, 1.0]`). The valid package has primary evaluation ID
`known_geometry_primary_evaluation_v1_ab82d17891ec4a22adae` and canonical digest
`eb9e4c9ee4bdb5430523495e6b7ec492bb5b8642a507b813da0c7685059e5867`.
The failure is final for this frozen primary split: Stage 2F replication is not
authorized, and any future protocol revision must be newly preregistered with
fresh disjoint calibration and held-out supports rather than tuned against this
primary result.

> Stage 2F0 post-failure redesign note — The committed v2 redesign specification
> binds the exact v1 protocol, analysis specification, calibration lock, and
> failed primary package while quarantining the consumed primary metric values
> from candidate selection. It confirms the zero-margin v1 threshold mechanism
> as a contract fact and retains line-family nuisance sensitivity as an unproven
> development hypothesis. The contract reserves fresh, mutually disjoint seed
> namespaces for 16-cluster-per-family development support, 32 calibration
> clusters, 16 primary clusters, and 16 replication clusters. Reservation is not
> execution authority.

The development design crosses observation-noise amplitudes `0`, `0.0075`,
`0.015`, and `0.03` with missing-point counts `0`, `2`, and `4`. It replays the
v1 observed-score rule for diagnosis only and defines a max-margin midpoint as
the sole v2 threshold candidate. One global scale remains the eligible research
question; per-family scale is a diagnostic ablation only, and condition-specific
thresholds remain forbidden. The primary design endpoint is the minimum
two-sided class margin. Every nuisance cell must preserve exact control
decisions and a strictly positive margin before a separate v2 preregistration
may be planned.

Stage 2F0 exact command set:

```sh
uv run pytest tests/test_known_geometry_v2_redesign.py tests/test_known_geometry_primary_evaluation.py tests/test_known_geometry_calibration_lock.py tests/test_known_geometry_analysis_spec.py tests/test_known_geometry_protocol.py tests/test_project_governance.py tests/test_validate_stage.py -q
uv run ng-validate-known-geometry-v2-redesign \
  --repo-root . \
  --redesign-spec protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json \
  --v1-protocol protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json \
  --v1-analysis-spec protocols/measurement_contracts/known_geometry_analysis_spec_v1.json
uv run python scripts/validate_stage.py known-geometry-v2-redesign
uv run ng-validate-project-governance --repo-root .
uv run python scripts/validate_stage.py no-model
```

Passing Stage 2F0 authorizes only preparation of an outside-Git v2 development
sensitivity execution plan. It does not authorize fixture generation,
development measurement, calibration, primary evaluation, replication, model
inference, or scientific claims. The next slice must implement and validate
that development execution plan before any development payload is generated.

> Stage 2F1 development-plan note — The deterministic plan partitions the 16
> development cluster indices into `DEVELOPMENT_FIT` (`0` through `7`) and
> `DEVELOPMENT_CHECK` (`8` through `15`) with disjoint aligned seed slices in
> all four namespaces. The fit half is further isolated into four scale-fit and
> four threshold-fit clusters. One global scale is fit from preserving line and
> cycle identities across every nuisance cell; one global max-margin midpoint
> threshold is then fit from the separate threshold-fit clusters across the
> complete grid. The check half may evaluate the fixed candidate but may not
> feed back into either fit.

The exact workload is 12 nuisance cells, 96 cases per cell, and 1,152 cases
overall: 576 fit and 576 check. Retaining 16, 14, or 12 points yields 120, 91,
or 66 unique pairs per case, respectively, for 106,368 planned pair
observations overall. The plan package contains only
`development_sensitivity_execution_plan.json` and
`report_package_manifest.json`. It generates no coordinates, observed frames,
metrics, scale, threshold, decisions, or scientific evidence.

Stage 2F1 exact command set:

```sh
uv run pytest tests/test_known_geometry_v2_development_plan.py tests/test_known_geometry_v2_redesign.py tests/test_known_geometry_primary_evaluation.py tests/test_known_geometry_calibration_lock.py tests/test_known_geometry_analysis_spec.py tests/test_known_geometry_protocol.py tests/test_project_governance.py tests/test_validate_stage.py -q
STAGE2F1_PLAN_DIR="$(mktemp -d /tmp/ng-known-geometry-v2-development-plan.XXXXXX)"
uv run ng-build-known-geometry-v2-development-plan \
  --repo-root . \
  --redesign-spec protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json \
  --v1-protocol protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json \
  --v1-analysis-spec protocols/measurement_contracts/known_geometry_analysis_spec_v1.json \
  --output-dir "$STAGE2F1_PLAN_DIR"
uv run ng-validate-known-geometry-v2-development-plan \
  --repo-root . \
  --redesign-spec protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json \
  --v1-protocol protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json \
  --v1-analysis-spec protocols/measurement_contracts/known_geometry_analysis_spec_v1.json \
  --report-dir "$STAGE2F1_PLAN_DIR"
uv run python scripts/validate_stage.py known-geometry-v2-development-plan
```

Passing Stage 2F1 establishes plan readiness only. Development execution still
requires a separately implemented runner and the explicit future flag
`--authorize-v2-development-sensitivity-execution`. Calibration, held-out
primary, replication, model inference, and scientific claims remain blocked.

> Stage 2F2 runner note — The development runner is implemented behind the
> exact Stage 2F1 authorization flag. Its payload-free preflight binds the
> deterministic plan, formal metric contract, v1 quarantine, runner
> configuration, exact workload, and two-file aggregate-only output contract.
> It generates no development case, selects no scale or threshold, and reads no
> v1 primary or reserved v2 split during validation.

The future execution path materializes all 1,152 planned development cases in
memory. Clusters `0` through `3` generate the complete six-condition matrix but
only the preserving line and cycle identities contribute to the global scale.
Clusters `4` through `7` fit the single global max-margin midpoint threshold.
Only strict rounded fit separation opens clusters `8` through `15` for the
fixed-candidate check. The persisted package is limited to
`development_sensitivity_summary.json` and `report_package_manifest.json`; raw
coordinates, observed frames, distance vectors, and per-case metric rows are
forbidden.

Stage 2F2 pre-execution command set:

```sh
uv run pytest tests/test_known_geometry_v2_development_runner.py tests/test_known_geometry_v2_development_plan.py tests/test_known_geometry_v2_redesign.py tests/test_known_geometry_primary_evaluation.py tests/test_known_geometry_calibration_lock.py tests/test_known_geometry_analysis_spec.py tests/test_known_geometry_protocol.py tests/test_project_governance.py tests/test_validate_stage.py -q
uv run ng-validate-known-geometry-v2-development-runner \
  --repo-root . \
  --redesign-spec protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json \
  --v1-protocol protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json \
  --v1-analysis-spec protocols/measurement_contracts/known_geometry_analysis_spec_v1.json \
  --formal-metric-protocol protocols/metric_contracts/sno_formal_metrics_v1.json
uv run python scripts/validate_stage.py known-geometry-v2-development-runner
```

The command below is intentionally excluded from Stage 2F2 validation and must
not be run merely because the runner preflight passes. It is the separate
development-measurement authorization boundary:

```sh
uv run ng-run-known-geometry-v2-development-sensitivity \
  --repo-root . \
  --plan-dir /outside-git/stage2f1-development-plan \
  --redesign-spec protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json \
  --v1-protocol protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json \
  --v1-analysis-spec protocols/measurement_contracts/known_geometry_analysis_spec_v1.json \
  --formal-metric-protocol protocols/metric_contracts/sno_formal_metrics_v1.json \
  --output-dir /outside-git/stage2f2-development-execution \
  --authorize-v2-development-sensitivity-execution
```

Stage 2F2 was subsequently executed once after explicit authorization. The
frozen 1,152-case, 106,368-pair workload passed all 12 fixed-candidate nuisance
cells with exact expected decisions and a minimum two-sided margin of
`0.108910005248`. The preserved outside-Git package has development execution
ID `known_geometry_v2_development_execution_v1_f59c1512325df7ad92c4` and
canonical summary digest
`262fffd0351a2cacbf97d4cbb1dcbd00e4e53a991dc9246b384522b2617e169e`.
That result is development-only synthetic sensitivity evidence. It does not
authorize a rerun, calibration, held-out primary, replication, model inference,
or scientific claims.

> Stage 2F3 preregistration note — The committed v2 preregistration binds the
> exact passing Stage 2F2 package by execution ID, plan and summary digests,
> exact file hashes, and fit/check support digests. It admits the one-global-
> scale and max-margin-midpoint procedures but deliberately does not copy the
> development numeric scale or threshold into the confirmatory contract.

Calibration reserves 32 clusters per family across the same 12 nuisance cells.
Indices `0` through `15` are isolated for global scale fitting from preserving
line and cycle identities; indices `16` through `31` are isolated for the one
global threshold fit. The calibration workload is frozen at 2,304 cases and
212,736 pair observations. Primary and replication each retain their separate
16-cluster-per-family, 1,152-case, 106,368-pair supports. Both are one-shot,
must use the unchanged calibration lock, and cannot pool results or feed back
into parameter selection.

Stage 2F3 exact command set:

```sh
uv run pytest tests/test_known_geometry_v2_preregistration.py tests/test_known_geometry_v2_development_runner.py tests/test_known_geometry_v2_development_plan.py tests/test_known_geometry_v2_redesign.py tests/test_known_geometry_primary_evaluation.py tests/test_known_geometry_calibration_lock.py tests/test_known_geometry_analysis_spec.py tests/test_known_geometry_protocol.py tests/test_project_governance.py tests/test_validate_stage.py -q
uv run ng-validate-known-geometry-v2-preregistration \
  --repo-root . \
  --spec protocols/measurement_contracts/known_geometry_v2_preregistration_spec_v1.json \
  --redesign-spec protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json \
  --v1-protocol protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json \
  --v1-analysis-spec protocols/measurement_contracts/known_geometry_analysis_spec_v1.json \
  --formal-metric-protocol protocols/metric_contracts/sno_formal_metrics_v1.json
uv run ng-validate-known-geometry-v2-preregistration \
  --repo-root . \
  --development-plan-dir /outside-git/stage2f1-development-plan \
  --development-report-dir /outside-git/stage2f2-development-execution
uv run python scripts/validate_stage.py known-geometry-v2-preregistration
```

The short second validation command uses default committed protocol paths and
is the optional exact outside-Git lineage recheck. The default command remains
CI-safe and payload-free. Passing Stage 2F3 authorizes only implementation and
preflight of a guarded v2 calibration runner. The future flag
`--authorize-v2-calibration-execution` is frozen by the contract but no such
execution is authorized or performed in this stage. Calibration failure must
be preserved without retry under the same preregistration.

> Stage 2F4 calibration-runner note — The supported runner is now implemented
> and bound to the exact Stage 2F3 preregistration. Its default validator checks
> the disjoint scale/threshold partitions, 2,304-case workload, exact flag,
> aggregate-only two-file package, and primary/replication exclusions without
> generating or reading any reserved calibration fixture.

Stage 2F4 exact pre-execution command set:

```sh
uv run pytest tests/test_known_geometry_v2_calibration_runner.py tests/test_known_geometry_v2_preregistration.py tests/test_known_geometry_v2_development_runner.py tests/test_known_geometry_v2_development_plan.py tests/test_known_geometry_v2_redesign.py tests/test_known_geometry_primary_evaluation.py tests/test_known_geometry_calibration_lock.py tests/test_known_geometry_analysis_spec.py tests/test_known_geometry_protocol.py tests/test_project_governance.py tests/test_validate_stage.py -q
uv run ng-validate-known-geometry-v2-calibration-runner \
  --repo-root . \
  --preregistration protocols/measurement_contracts/known_geometry_v2_preregistration_spec_v1.json \
  --redesign-spec protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json \
  --v1-protocol protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json \
  --v1-analysis-spec protocols/measurement_contracts/known_geometry_analysis_spec_v1.json \
  --formal-metric-protocol protocols/metric_contracts/sno_formal_metrics_v1.json
uv run python scripts/validate_stage.py known-geometry-v2-calibration-runner
```

The command below is retained as the exact historical execution surface. The
frozen Stage 2F4 calibration split has now been consumed once and passed. Do
not run it again under the same preregistration:

```sh
uv run ng-run-known-geometry-v2-calibration \
  --repo-root . \
  --preregistration protocols/measurement_contracts/known_geometry_v2_preregistration_spec_v1.json \
  --redesign-spec protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json \
  --v1-protocol protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json \
  --v1-analysis-spec protocols/measurement_contracts/known_geometry_analysis_spec_v1.json \
  --formal-metric-protocol protocols/metric_contracts/sno_formal_metrics_v1.json \
  --output-dir /outside-git/stage2f4-calibration \
  --authorize-v2-calibration-execution
```

The preserved passing calibration package authorizes only implementation and
preflight of the guarded primary evaluator. It does not authorize primary or
replication execution and is not held-out, model, or scientific evidence.

> Stage 2F5 primary-evaluator note — The evaluator binds to the immutable
> aggregate-only Stage 2F4 lock, freezes the 1,152-case primary workload and
> 10,000-resample family-stratified cluster bootstrap, refuses unauthorized
> execution before output creation or primary generation, and persists only a
> two-file aggregate package. Default preflight reads no primary support.

Stage 2F5 exact pre-primary command set:

```sh
uv run pytest tests/test_known_geometry_v2_primary_evaluator.py tests/test_known_geometry_v2_calibration_runner.py tests/test_known_geometry_v2_preregistration.py tests/test_known_geometry_v2_development_runner.py tests/test_known_geometry_v2_development_plan.py tests/test_known_geometry_v2_redesign.py tests/test_known_geometry_primary_evaluation.py tests/test_known_geometry_calibration_lock.py tests/test_known_geometry_analysis_spec.py tests/test_known_geometry_protocol.py tests/test_project_governance.py tests/test_validate_stage.py -q
uv run ng-validate-known-geometry-v2-primary-evaluator \
  --repo-root . \
  --preregistration protocols/measurement_contracts/known_geometry_v2_preregistration_spec_v1.json \
  --redesign-spec protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json \
  --v1-protocol protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json \
  --v1-analysis-spec protocols/measurement_contracts/known_geometry_analysis_spec_v1.json \
  --formal-metric-protocol protocols/metric_contracts/sno_formal_metrics_v1.json
uv run ng-validate-known-geometry-v2-primary-evaluator \
  --repo-root . \
  --calibration-package-dir /outside-git/stage2f4-calibration
uv run python scripts/validate_stage.py known-geometry-v2-primary-evaluator
```

The command below is retained as the exact historical execution surface. The
frozen Stage 2F5 primary split has now been consumed once and passed. Do not
run it again, retry it, or refit under this preregistration:

```sh
uv run ng-run-known-geometry-v2-primary-evaluation \
  --repo-root . \
  --preregistration protocols/measurement_contracts/known_geometry_v2_preregistration_spec_v1.json \
  --redesign-spec protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json \
  --v1-protocol protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json \
  --v1-analysis-spec protocols/measurement_contracts/known_geometry_analysis_spec_v1.json \
  --formal-metric-protocol protocols/metric_contracts/sno_formal_metrics_v1.json \
  --calibration-package-dir /outside-git/stage2f4-calibration \
  --output-dir /outside-git/stage2f5-primary \
  --authorize-v2-primary-evaluation
```

The preserved Stage 2F5 package passed all 12 nuisance cells with exact expected
decisions. It is held-out synthetic primary evidence only and does not authorize
replication, model-facing claims, or scientific claims.

> Stage 2F6 replication-evaluator note — The evaluator binds to the exact
> passing Stage 2F4 calibration lock and Stage 2F5 primary aggregate, freezes
> the independent 1,152-case replication workload and 10,000-resample
> family-stratified cluster bootstrap, refuses unauthorized execution before
> output creation or replication generation, forbids refitting and primary
> pooling, and persists only a two-file aggregate package. Default preflight
> reads no replication support.

Stage 2F6 exact pre-replication command set:

```sh
uv run pytest tests/test_known_geometry_v2_replication_evaluator.py tests/test_known_geometry_v2_primary_evaluator.py tests/test_known_geometry_v2_calibration_runner.py tests/test_known_geometry_v2_preregistration.py tests/test_known_geometry_v2_development_runner.py tests/test_known_geometry_v2_development_plan.py tests/test_known_geometry_v2_redesign.py tests/test_known_geometry_primary_evaluation.py tests/test_known_geometry_calibration_lock.py tests/test_known_geometry_analysis_spec.py tests/test_known_geometry_protocol.py tests/test_project_governance.py tests/test_validate_stage.py -q
uv run ng-validate-known-geometry-v2-replication-evaluator \
  --repo-root . \
  --preregistration protocols/measurement_contracts/known_geometry_v2_preregistration_spec_v1.json \
  --redesign-spec protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json \
  --v1-protocol protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json \
  --v1-analysis-spec protocols/measurement_contracts/known_geometry_analysis_spec_v1.json \
  --formal-metric-protocol protocols/metric_contracts/sno_formal_metrics_v1.json
uv run ng-validate-known-geometry-v2-replication-evaluator \
  --repo-root . \
  --calibration-package-dir /outside-git/stage2f4-calibration \
  --primary-package-dir /outside-git/stage2f5-primary
uv run python scripts/validate_stage.py known-geometry-v2-replication-evaluator
```

The command below is retained as the exact historical execution surface. The
frozen Stage 2F6 replication split has now been consumed once and passed. Do
not run it again, retry it, refit it, or pool it with primary under this
preregistration:

```sh
uv run ng-run-known-geometry-v2-replication \
  --repo-root . \
  --preregistration protocols/measurement_contracts/known_geometry_v2_preregistration_spec_v1.json \
  --redesign-spec protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json \
  --v1-protocol protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json \
  --v1-analysis-spec protocols/measurement_contracts/known_geometry_analysis_spec_v1.json \
  --formal-metric-protocol protocols/metric_contracts/sno_formal_metrics_v1.json \
  --calibration-package-dir /outside-git/stage2f4-calibration \
  --primary-package-dir /outside-git/stage2f5-primary \
  --output-dir /outside-git/stage2f6-replication \
  --authorize-v2-replication
```

The preserved Stage 2F6 package passed all 1,152 cases across all 12 nuisance
cells. Its minimum two-sided class margin was `0.087597704689`; preserve
recall, reject recall, balanced accuracy, and out-of-library abstention were all
`1.0`, with separate 10,000-resample 95% clustered-bootstrap intervals of
`[1.0, 1.0]`. The canonical replication-evaluation digest is
`5b5e66df4a8d90dedb35dc4aaecb93c26a4992f748a6aeaabbf3d2e20628eef1`.

Revalidate the preserved aggregate package without recomputing either split:

```sh
uv run ng-validate-known-geometry-v2-replication-evaluator \
  --repo-root . \
  --calibration-package-dir /outside-git/stage2f4-calibration \
  --primary-package-dir /outside-git/stage2f5-primary \
  --report-dir /outside-git/stage2f6-replication
```

See the claim-bounded
[Stage 2F6 evidence review](reviews/stage2f6-known-geometry-v2-replication-evidence-review-2026-08-02.md).
This closes the independent synthetic line/cycle `PS_v1` pilot, not the full
Stage 2 family and metric program, model-facing validation, or a scientific
claim.

### Stage 2G model-entry preregistration

The
[Stage 2G model-entry and visualization readiness contract](plans/stage2g-model-entry-and-visualization-readiness-contract-2026-08-02.md)
is now backed by the frozen machine-readable
[`known_geometry_stage2g_model_entry_preregistration_v1.json`](../protocols/measurement_contracts/known_geometry_stage2g_model_entry_preregistration_v1.json)
artifact and a fail-closed validator. The contract reserves fresh disjoint
metric-training, calibration, primary, and replication namespaces; freezes the
line/cycle/tree family boundary, preserving and destructive observer frames,
`PS_v1`/`PSE_v1`/`LGD_v1` bundle, topology-adapter family, nuisance grid, and
separate 10,000-resample held-out uncertainty; and blocks every execution
authority.

Validate the frozen builder, canonical digest, seed isolation, leakage
firewall, mutation rejection, and CLI wiring with:

```sh
uv run pytest \
  tests/test_known_geometry_stage2g_preregistration.py \
  tests/test_known_geometry_v2_preregistration.py \
  tests/test_formal_metrics.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-known-geometry-stage2g-preregistration \
  --repo-root . \
  --spec protocols/measurement_contracts/known_geometry_stage2g_model_entry_preregistration_v1.json \
  --v2-preregistration protocols/measurement_contracts/known_geometry_v2_preregistration_spec_v1.json \
  --v2-redesign-spec protocols/measurement_contracts/known_geometry_v2_redesign_spec_v1.json \
  --v1-protocol protocols/measurement_contracts/known_geometry_measurement_protocol_v1.json \
  --v1-analysis-spec protocols/measurement_contracts/known_geometry_analysis_spec_v1.json \
  --formal-metric-protocol protocols/metric_contracts/sno_formal_metrics_v1.json
uv run python scripts/validate_stage.py known-geometry-stage2g-preregistration
```

The canonical Stage 2G preregistration digest is
`5cbde3a1e731f7d66c01eae22a5b9610c554c66c19758a0fbb5d79f9b37f3826`.
No Stage 2F split is reopened by validation, and no Stage 2G support is
generated or read.

### Stage 2G generator, analysis, and guarded training/calibration runner

The payload-free generator contract and premeasurement analysis specification
are now frozen at
[`known_geometry_stage2g_generator_spec_v1.json`](../protocols/measurement_contracts/known_geometry_stage2g_generator_spec_v1.json)
and
[`known_geometry_stage2g_premeasurement_analysis_spec_v1.json`](../protocols/measurement_contracts/known_geometry_stage2g_premeasurement_analysis_spec_v1.json).
Generator validation traverses 324 nonreserved, in-memory sentinel cases across
the family, frame, nuisance, abstention, and no-geometry paths. The public
validation surface rejects all preregistered role seeds before fixture creation
and persists no raw or per-case payload. A separate authorization-first in-memory
interface is available only to the guarded runner and cannot access primary or
replication support. The total reserved workload remains contract metadata:
20,736 cases across metric training, calibration, primary, and replication.

The analysis contract binds `PS_v1` scale fitting to the formal v1
least-squares-through-origin estimator, selects a threshold from finite support
values plus adjacent midpoints, and freezes the local-radius and topology
parameter rules; exact preserving-frame equivalence; projection
and destructive-control ordering; the separate 10,000-resample held-out
bootstrap; conjunctive gate and failure semantics; and an aggregate-only output
schema suitable for UI implementation. It contains no selected numeric
parameter or metric result. The guarded runner implements the exact 576-case
metric-training and 5,184-case calibration workloads, two-file aggregate lock
packages outside Git, failure preservation, and primary/replication exclusion.
Its preflight generates no reserved support and reads no metric.

```sh
uv run pytest \
  tests/test_known_geometry_stage2g_training_calibration_runner.py \
  tests/test_known_geometry_stage2g_generator.py \
  tests/test_known_geometry_stage2g_analysis_spec.py \
  tests/test_known_geometry_stage2g_preregistration.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-known-geometry-stage2g-generator \
  --repo-root . \
  --generator-spec protocols/measurement_contracts/known_geometry_stage2g_generator_spec_v1.json \
  --preregistration protocols/measurement_contracts/known_geometry_stage2g_model_entry_preregistration_v1.json
uv run ng-validate-known-geometry-stage2g-analysis-spec \
  --repo-root . \
  --analysis-spec protocols/measurement_contracts/known_geometry_stage2g_premeasurement_analysis_spec_v1.json \
  --preregistration protocols/measurement_contracts/known_geometry_stage2g_model_entry_preregistration_v1.json \
  --generator-spec protocols/measurement_contracts/known_geometry_stage2g_generator_spec_v1.json
uv run python scripts/validate_stage.py known-geometry-stage2g-generator
uv run python scripts/validate_stage.py known-geometry-stage2g-analysis-spec
uv run ng-validate-known-geometry-stage2g-training-calibration-runner \
  --repo-root . \
  --preregistration protocols/measurement_contracts/known_geometry_stage2g_model_entry_preregistration_v1.json \
  --generator-spec protocols/measurement_contracts/known_geometry_stage2g_generator_spec_v1.json \
  --analysis-spec protocols/measurement_contracts/known_geometry_stage2g_premeasurement_analysis_spec_v1.json \
  --formal-metric-protocol protocols/metric_contracts/sno_formal_metrics_v1.json
uv run python scripts/validate_stage.py known-geometry-stage2g-training-calibration-runner
```

The generator contract digest is
`0ac2f6aca4e838f70f3a598f6bed43d8ebe3b5b121f91af306db58924bfc5ea6`;
the analysis contract digest is
`29629b3095454976a04f5c961543375ea9f41d0db5fadccfd80a401ac4e459de`.
Passing preflight does not authorize either runner. The following historical
one-shot command was authorized and consumed exactly once on 2026-08-02; do
not run it again under this contract:

```sh
uv run ng-run-known-geometry-stage2g-metric-training \
  --repo-root . \
  --preregistration protocols/measurement_contracts/known_geometry_stage2g_model_entry_preregistration_v1.json \
  --generator-spec protocols/measurement_contracts/known_geometry_stage2g_generator_spec_v1.json \
  --analysis-spec protocols/measurement_contracts/known_geometry_stage2g_premeasurement_analysis_spec_v1.json \
  --formal-metric-protocol protocols/metric_contracts/sno_formal_metrics_v1.json \
  --output-dir /outside-git/stage2g-metric-training \
  --authorize-stage2g-metric-training-execution
```

The resulting exact package passed as
`stage2g_metric_training_lock_9d9e7e159ca1da6eb140`, with lock canonical
SHA-256 `53066503933320e47a23f9f3ce9c33a16f81ec53c0b131296b2f7bd1ebd55914`.
It froze formal scale `0.999594074133`, local radius `0.6653932671`, and 19
topology candidates. The aggregate receipt is in the
[Stage 2G metric-training lock review](reviews/stage2g-known-geometry-metric-training-lock-review-2026-08-02.md).
Metric training must not be regenerated or retried.

The following historical calibration command was separately authorized and
consumed exactly once on 2026-08-02 against that exact passing package; do not
run it again under this contract:

```sh
uv run ng-run-known-geometry-stage2g-calibration \
  --repo-root . \
  --preregistration protocols/measurement_contracts/known_geometry_stage2g_model_entry_preregistration_v1.json \
  --generator-spec protocols/measurement_contracts/known_geometry_stage2g_generator_spec_v1.json \
  --analysis-spec protocols/measurement_contracts/known_geometry_stage2g_premeasurement_analysis_spec_v1.json \
  --formal-metric-protocol protocols/metric_contracts/sno_formal_metrics_v1.json \
  --metric-training-report-dir /outside-git/stage2g-metric-training \
  --output-dir /outside-git/stage2g-calibration \
  --authorize-stage2g-calibration-execution
```

The resulting exact package failed as
`stage2g_calibration_lock_d45935d44f425f630bd8`, with lock canonical SHA-256
`4162c003d465bdc37d618faa13d3d0c89c8d73877a9b999e93d56b8d4afda42f`.
The abstention control passed, but the frozen `PS_v1` separation and topology
adapter gates failed. The aggregate receipt is in the
[Stage 2G calibration lock review](reviews/stage2g-known-geometry-calibration-lock-review-2026-08-02.md).

Validate both immutable packages without support regeneration using:

```sh
uv run ng-validate-known-geometry-stage2g-training-calibration-runner \
  --repo-root . \
  --metric-training-report-dir $NG_LAB_ROOT/reports/known-geometry-stage2g/metric-training-v1 \
  --calibration-report-dir $NG_LAB_ROOT/reports/known-geometry-stage2g/calibration-v1
```

Do not retry or access held-out support. The versioned failure review is
preserved, and the redesign contract below is the completed response to that
failure. Primary, replication, Stage 3A, Pythia 70M, and every larger model
remain unauthorized.

### Stage 2G v2 post-failure redesign contract

The failure review is now bound by the frozen machine-readable
[`known_geometry_stage2g_v2_redesign_spec_v1.json`](../protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json)
contract. The redesign replaces the failed one-global-threshold classifier with
a matched within-cluster ordering margin; separates distance preservation,
local geometry, topology class, edge rewiring, and abstention; and makes
topology confirmatory only at zero missing points over an observer-identifiable
graph-geodesic target. Positive missingness returns the explicit
`ABSTAIN_TOPOLOGY_PARTIAL_OBSERVATION` state. Degree-preserving rewiring is
tested by edge fidelity rather than an impossible topology-class change, and
the family-ID router remains a negative baseline rather than OOD evidence.

The contract reserves five fresh disjoint 16-cluster role namespaces starting
at 51001, 61001, 71001, 81001, and 91001. They are reservations only: this
slice generates no support, fits no numeric parameter, reads no held-out role,
and loads no model.

```sh
uv run pytest \
  tests/test_known_geometry_stage2g_v2_redesign.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-known-geometry-stage2g-v2-redesign \
  --repo-root . \
  --redesign-spec protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json \
  --preregistration protocols/measurement_contracts/known_geometry_stage2g_model_entry_preregistration_v1.json \
  --generator-spec protocols/measurement_contracts/known_geometry_stage2g_generator_spec_v1.json \
  --analysis-spec protocols/measurement_contracts/known_geometry_stage2g_premeasurement_analysis_spec_v1.json \
  --formal-metric-protocol protocols/metric_contracts/sno_formal_metrics_v1.json \
  --failure-review docs/reviews/stage2g-known-geometry-calibration-failure-review-2026-08-02.md
uv run python scripts/validate_stage.py known-geometry-stage2g-v2-redesign
```

The canonical redesign digest is
`70a2e6a193c2d34091c192456eb7ac48de656dbd9b0e241f88f051921e467351`.
Passing validation authorizes only the next payload-free generator and
premeasurement analysis implementation. It does not authorize development,
calibration, held-out, replication, Stage 3A, or model execution.

### Stage 2G v2 generator and premeasurement analysis

The redesign is now implemented by the frozen payload-free
[`known_geometry_stage2g_v2_generator_spec_v1.json`](../protocols/measurement_contracts/known_geometry_stage2g_v2_generator_spec_v1.json)
and
[`known_geometry_stage2g_v2_premeasurement_analysis_spec_v1.json`](../protocols/measurement_contracts/known_geometry_stage2g_v2_premeasurement_analysis_spec_v1.json)
contracts. The observer receives separate distance and topology channels. The
topology channel is a unit-edge graph-geodesic metric whose clean adjacency is
recoverable by metric decomposition; family identity, reference edges, and
audit truth never enter the adapter input.

Sentinel validation covers 264 nonreserved, in-memory cases and persists none.
It confirms deterministic channel construction, the observer firewall, exact
clean line/cycle/nonpath-tree reconstruction, explicit abstention under partial
topology, and the distinction between an unchanged degree-preserving topology
class and changed edge fidelity. These are software checks, not topology or OOD
evidence. The reserved workload remains metadata only: 21,120 cases across the
fresh development, metric-training, calibration, primary, and replication
roles.

The analysis contract freezes a six-candidate dimensionless topology-tolerance
grid for future development-only selection, matched `PS_v1`/`PSE_v1`/`LGD_v1`
ordering margins, observer-only split-conformal features, zero-missing topology
gates, positive-missing abstention, and aggregate family-by-frame-by-cell
failure localization. It contains no selected parameter or metric result.

```sh
uv run pytest \
  tests/test_known_geometry_stage2g_v2_generator.py \
  tests/test_known_geometry_stage2g_v2_analysis_spec.py \
  tests/test_known_geometry_stage2g_v2_redesign.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-known-geometry-stage2g-v2-generator \
  --repo-root . \
  --generator-spec protocols/measurement_contracts/known_geometry_stage2g_v2_generator_spec_v1.json \
  --redesign-spec protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json
uv run ng-validate-known-geometry-stage2g-v2-analysis-spec \
  --repo-root . \
  --analysis-spec protocols/measurement_contracts/known_geometry_stage2g_v2_premeasurement_analysis_spec_v1.json \
  --generator-spec protocols/measurement_contracts/known_geometry_stage2g_v2_generator_spec_v1.json \
  --redesign-spec protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json
uv run python scripts/validate_stage.py known-geometry-stage2g-v2-generator
uv run python scripts/validate_stage.py known-geometry-stage2g-v2-analysis-spec
```

The canonical generator digest is
`59a45439c80074f49c95f09d988b76a46b12e90040a9044ebf22b0e4cc855dbb`;
the canonical analysis digest is
`d0c103d235d28f68013e221c24e202da83301e13474f3c7355459915a5e5ee70`.
At that historical point the next gate was the development execution described
below. That role has since been consumed and failed operationally; passing the
generator and analysis contracts never authorized support generation by
themselves and does not authorize a retry.

### Stage 2G v2 development plan and guarded runner

The deterministic Stage 2G v2 development plan partitions only the fresh
`V2_REDESIGN_DEVELOPMENT` role. Clusters 0–3 fit provisional development-only
distance and observer-feature references, clusters 4–7 rank the six frozen
topology-tolerance candidates and fit a provisional conformal cutoff, and
clusters 8–15 check the selected candidate without refitting. These internal
subroles are disjoint and cannot be reused as metric-training, calibration, or
held-out evidence.

The plan covers exactly 4,224 cases: 1,056 reference-fit, 1,056 candidate-
selection, and 2,112 check cases. A selection failure stops before check support
is generated. A check failure is preserved and stops before metric training.
Development-fitted scale, radius, OOD reference, cutoff, and topology tolerance
are nonportable; later fresh roles must refit their own allowed parameters.

The runner preflight validates the plan, upstream digests, formal metric
protocol, exact aggregate-only package, and authorization-first guard. It does
not generate reserved support, read a metric, select a candidate, open check or
held-out roles, or load a model.

```sh
uv run pytest \
  tests/test_known_geometry_stage2g_v2_development_plan.py \
  tests/test_known_geometry_stage2g_v2_development_runner.py \
  tests/test_known_geometry_stage2g_v2_analysis_spec.py \
  tests/test_known_geometry_stage2g_v2_generator.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-build-known-geometry-stage2g-v2-development-plan \
  --repo-root . \
  --output-dir /outside-git/stage2g-v2-development-plan
uv run ng-validate-known-geometry-stage2g-v2-development-plan \
  --repo-root . \
  --redesign-spec protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json \
  --generator-spec protocols/measurement_contracts/known_geometry_stage2g_v2_generator_spec_v1.json \
  --analysis-spec protocols/measurement_contracts/known_geometry_stage2g_v2_premeasurement_analysis_spec_v1.json
uv run ng-validate-known-geometry-stage2g-v2-development-runner \
  --repo-root . \
  --redesign-spec protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json \
  --generator-spec protocols/measurement_contracts/known_geometry_stage2g_v2_generator_spec_v1.json \
  --analysis-spec protocols/measurement_contracts/known_geometry_stage2g_v2_premeasurement_analysis_spec_v1.json \
  --formal-metric-protocol protocols/metric_contracts/sno_formal_metrics_v1.json
uv run python scripts/validate_stage.py known-geometry-stage2g-v2-development-plan
uv run python scripts/validate_stage.py known-geometry-stage2g-v2-development-runner
```

The one-shot execution surface was invoked once against its exact outside-Git
plan and ended as the valid aggregate-only `FAIL_OPERATIONAL` execution
`known_geometry_stage2g_v2_development_execution_v1_d3dcb2ca29051b61d52e`.
It admitted no candidate, provisional parameter, support digest, or check
result, and it did not access held-out support or a model. The role is consumed
and must not be rerun under the same contract.

The payload-free operational-failure review binds that exact package and
reproduces an unavoidable OOD-reference defect using only the complete
nonreserved sentinel grid. It records that `distance_q50` and
`triangle_slack_q10` have zero MAD for every frozen candidate while preserving
the historical limitation that the old package did not record the exact first
raise site. The default validator does not open the outside-Git package or
regenerate reserved support:

```sh
uv run pytest \
  tests/test_known_geometry_stage2g_v2_operational_failure_review.py \
  tests/test_known_geometry_stage2g_v2_development_runner.py \
  tests/test_known_geometry_stage2g_v2_analysis_spec.py \
  tests/test_known_geometry_stage2g_v2_generator.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-known-geometry-stage2g-v2-operational-failure-review \
  --repo-root . \
  --redesign-spec protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json \
  --generator-spec protocols/measurement_contracts/known_geometry_stage2g_v2_generator_spec_v1.json \
  --analysis-spec protocols/measurement_contracts/known_geometry_stage2g_v2_premeasurement_analysis_spec_v1.json \
  --failure-review docs/reviews/stage2g-v2-development-operational-failure-review-2026-08-03.md
uv run python scripts/validate_stage.py known-geometry-stage2g-v2-operational-failure-review
```

An optional metadata-only recheck can bind the preserved exact packages
without recomputing their support:

```sh
uv run ng-validate-known-geometry-stage2g-v2-operational-failure-review \
  --repo-root . \
  --plan-dir /outside-git/stage2g-v2-development-plan \
  --report-dir /outside-git/stage2g-v2-development-execution
```

The historical execution command is retained only as a consumed audit surface:

```sh
uv run ng-run-known-geometry-stage2g-v2-development \
  --repo-root . \
  --plan-dir /outside-git/stage2g-v2-development-plan \
  --output-dir /outside-git/stage2g-v2-development-execution \
  --authorize-stage2g-v2-development-execution
```

Do not invoke it again. The next eligible artifact is a versioned payload-free
successor contract with corrected OOD feature semantics and fresh disjoint
support reservations. It grants no execution authority. Metric training,
calibration, primary, replication, Stage 3A, and model inference remain blocked.

### Stage 2G v3 payload-free successor contract

The v3 successor contract binds the exact consumed v2 failure and freezes one
common OOD feature space across all six topology candidates. It excludes four
features from OOD scoring only: `distance_q50`, `graph_edge_density`,
`graph_max_degree_fraction`, and `triangle_slack_q10`. The graph features remain
available to the separate topology and edge-fidelity endpoints. The contract
does not add a numeric epsilon and forbids feature removal after fresh support
is observed.

The nonreserved end-to-end gate fits the nine eligible features on 252 sentinel
reference cases and scores 12 sentinel out-of-library cases for every candidate.
All eligible MADs are strictly positive and all six fit-and-score paths complete.
These are software-design checks, not calibrated OOD performance or scientific
evidence.

Fresh namespaces are reserved for v3 development, metric training, calibration,
primary, and replication roles. They are disjoint from the v1 and v2 namespaces,
but reservation does not authorize generation or access.

```sh
uv run pytest \
  tests/test_known_geometry_stage2g_v3_successor_contract.py \
  tests/test_known_geometry_stage2g_v2_operational_failure_review.py \
  tests/test_known_geometry_stage2g_v2_analysis_spec.py \
  tests/test_known_geometry_stage2g_v2_generator.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-known-geometry-stage2g-v3-successor-contract \
  --repo-root . \
  --contract protocols/measurement_contracts/known_geometry_stage2g_v3_successor_contract_v1.json \
  --preregistration protocols/measurement_contracts/known_geometry_stage2g_model_entry_preregistration_v1.json \
  --redesign-spec protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json \
  --generator-spec protocols/measurement_contracts/known_geometry_stage2g_v2_generator_spec_v1.json \
  --analysis-spec protocols/measurement_contracts/known_geometry_stage2g_v2_premeasurement_analysis_spec_v1.json \
  --failure-review docs/reviews/stage2g-v2-development-operational-failure-review-2026-08-03.md
uv run python scripts/validate_stage.py known-geometry-stage2g-v3-successor-contract
```

The canonical successor-contract digest is
`0397b49a2956c74d1e8dc6d4a218772556f5ec6108bff17f5217219dd52482ee`.
Its payload-free v3 generator and analysis implementation is now frozen and
validated below. Support generation, execution, held-out access, and model
inference remain blocked.

### Stage 2G v3 payload-free generator and analysis

The v3 generator inherits the exact v2 fixture geometry, transform, two-channel
observer, missingness, and audit-firewall mechanics. Its only generator changes
are the v3 schema metadata and the fresh successor role/seed reservations. The
contract describes 4,224 cases per role and 21,120 cases across all five roles,
but exposes no reserved-generation CLI and invokes no reserved-bundle builder.

The v3 analysis filters the inherited 13 observer-computable features to the
exact nine-feature common OOD space frozen by the successor contract. It fails
closed on any nonpositive MAD and forbids an epsilon, scale floor, or feature
removal after reserved support is observed. Its independent nonreserved gate
fits 252 reference rows and scores 12 out-of-library rows for all six topology
candidates. No conformal cutoff or other numeric parameter is selected.

```sh
uv run pytest \
  tests/test_known_geometry_stage2g_v3_generator.py \
  tests/test_known_geometry_stage2g_v3_analysis_spec.py \
  tests/test_known_geometry_stage2g_v3_successor_contract.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-known-geometry-stage2g-v3-generator \
  --repo-root . \
  --generator-spec protocols/measurement_contracts/known_geometry_stage2g_v3_generator_spec_v1.json \
  --successor-contract protocols/measurement_contracts/known_geometry_stage2g_v3_successor_contract_v1.json \
  --redesign-spec protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json \
  --v2-generator-spec protocols/measurement_contracts/known_geometry_stage2g_v2_generator_spec_v1.json
uv run ng-validate-known-geometry-stage2g-v3-analysis-spec \
  --repo-root . \
  --analysis-spec protocols/measurement_contracts/known_geometry_stage2g_v3_premeasurement_analysis_spec_v1.json \
  --successor-contract protocols/measurement_contracts/known_geometry_stage2g_v3_successor_contract_v1.json \
  --redesign-spec protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json \
  --v2-analysis-spec protocols/measurement_contracts/known_geometry_stage2g_v2_premeasurement_analysis_spec_v1.json \
  --v3-generator-spec protocols/measurement_contracts/known_geometry_stage2g_v3_generator_spec_v1.json \
  --v2-generator-spec protocols/measurement_contracts/known_geometry_stage2g_v2_generator_spec_v1.json
uv run python scripts/validate_stage.py known-geometry-stage2g-v3-generator
uv run python scripts/validate_stage.py known-geometry-stage2g-v3-analysis-spec
```

The frozen generator digest is
`7f1c939f2cd9308f35c0086740027cd0dc10d743a8614ac147bd454e7e15492e`.
The frozen analysis digest is
`785171ebc1ae6a8895201b1b1c8e7ed3b79c035820ae5b8c91c9af32ac4c96ad`.
The payload-free v3 development plan and guarded runner now exist below.
Development execution still requires separate explicit authorization; metric
training, calibration, primary, replication, Stage 3A, and model inference
remain blocked.

### Stage 2G v3 payload-free development plan and guarded runner

The v3 plan partitions `V3_SUCCESSOR_DEVELOPMENT` into three internal,
non-reusable subroles: clusters 0–3 fit provisional development-only distance
parameters and the frozen nine-feature OOD reference; clusters 4–7 rank the six
topology candidates and fit a provisional conformal cutoff; clusters 8–15 are
an unopened fixed-candidate check. The exact workload remains 1,056 + 1,056 +
2,112 = 4,224 cases.

The runner preflight binds the successor, generator, updated analysis,
inherited v2 fixture mechanics, and formal metric protocol. Preflight invokes
no reserved-bundle builder. The future execution surface fails before creating
an output directory unless the exact
`--authorize-stage2g-v3-development-execution` flag is present. The subsequent
2026-08-04 readiness slice wrote and independently revalidated the exact
two-file plan package at
`$NG_LAB_ROOT/reports/stage2g-v3-development-readiness-20260804.c49bfc65/plan`;
it did not invoke that flag, create an execution directory, or generate or read
reserved support.

```sh
uv run pytest \
  tests/test_known_geometry_stage2g_v3_development_plan.py \
  tests/test_known_geometry_stage2g_v3_development_runner.py \
  tests/test_known_geometry_stage2g_v3_analysis_spec.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-known-geometry-stage2g-v3-development-plan \
  --repo-root . \
  --successor-contract protocols/measurement_contracts/known_geometry_stage2g_v3_successor_contract_v1.json \
  --generator-spec protocols/measurement_contracts/known_geometry_stage2g_v3_generator_spec_v1.json \
  --analysis-spec protocols/measurement_contracts/known_geometry_stage2g_v3_premeasurement_analysis_spec_v1.json
uv run ng-validate-known-geometry-stage2g-v3-development-runner \
  --repo-root . \
  --successor-contract protocols/measurement_contracts/known_geometry_stage2g_v3_successor_contract_v1.json \
  --redesign-spec protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json \
  --generator-spec protocols/measurement_contracts/known_geometry_stage2g_v3_generator_spec_v1.json \
  --analysis-spec protocols/measurement_contracts/known_geometry_stage2g_v3_premeasurement_analysis_spec_v1.json \
  --formal-metric-protocol protocols/metric_contracts/sno_formal_metrics_v1.json
uv run ng-build-known-geometry-stage2g-v3-development-plan \
  --repo-root . \
  --output-dir /outside-git/stage2g-v3-development-plan
uv run python scripts/validate_stage.py known-geometry-stage2g-v3-development-plan
uv run python scripts/validate_stage.py known-geometry-stage2g-v3-development-runner

# Future one-shot only; do not invoke without a separate explicit authorization.
uv run ng-run-known-geometry-stage2g-v3-development \
  --repo-root . \
  --plan-dir /outside-git/stage2g-v3-development-plan \
  --output-dir /outside-git/stage2g-v3-development-execution \
  --authorize-stage2g-v3-development-execution
```

The deterministic in-memory plan ID is
`known_geometry_stage2g_v3_development_execution_plan_v1_3626a9064e849a780edc`
with canonical digest
`b23c0107bc60f3fc2a7bca54e68b4f5f5f9cab686a3b3756141b60f6a8177b19`.
The staged serialized plan file has SHA-256
`3e42d8e999df60df90f6505c6873ed212a14c922082a73370be8b1c69b51188b`;
its manifest has SHA-256
`6139086bef24595b71ef8f1161c3ac28f684f188f112ed13a0a7b86823efbe7e`.
The runner-configuration digest is
`84e0fda35db9055e8e6526674e41dec9948a5be3a77f43741794d0c1a440f517`.
The plan package itself grants no execution authority. The separately
authorized one-shot was subsequently consumed once and is preserved as
`FAIL_DEVELOPMENT_CHECK`; it must not be rerun under v3.

### Stage 2G v3 development failure review

The static review binds the exact aggregate-only failed package and validates
the high-noise LGD control inversion without regenerating support. It confirms
that the v2 zero-MAD operational defect was repaired, localizes the recorded
LGD minimum to the line family at noise `0.03`, and classifies the four-case OOD
overrun as secondary finite-sample variation rather than a confirmed structural
defect. The exact cluster remains unrecoverable because raw and per-case rows
were intentionally not persisted.

```sh
uv run pytest \
  tests/test_known_geometry_stage2g_v3_failure_review.py \
  tests/test_known_geometry_stage2g_v3_development_runner.py \
  tests/test_known_geometry_stage2g_v3_development_plan.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-known-geometry-stage2g-v3-failure-review \
  --repo-root . \
  --successor-contract protocols/measurement_contracts/known_geometry_stage2g_v3_successor_contract_v1.json \
  --redesign-spec protocols/measurement_contracts/known_geometry_stage2g_v2_redesign_spec_v1.json \
  --generator-spec protocols/measurement_contracts/known_geometry_stage2g_v3_generator_spec_v1.json \
  --analysis-spec protocols/measurement_contracts/known_geometry_stage2g_v3_premeasurement_analysis_spec_v1.json \
  --failure-review docs/reviews/stage2g-v3-development-failure-review-2026-08-04.md
uv run python scripts/validate_stage.py known-geometry-stage2g-v3-failure-review

# Optional exact-package verification; reads aggregates only and never recomputes support.
uv run ng-validate-known-geometry-stage2g-v3-failure-review \
  --repo-root . \
  --plan-dir /outside-git/stage2g-v3-development-plan \
  --report-dir /outside-git/stage2g-v3-development-execution
```

The review authorizes no v3 retry, v4 contract, v4 execution, later role, model
run, or scientific claim. Its next gate is a separate payload-free successor
contract decision.

Use the local lab environment before running model smoke checks:

CI runs `uv run python scripts/validate_stage.py no-model-repo-local` so every
repository-local no-model test and contract check remains mandatory without
assuming access to a private sibling repository. The two System Resonance
cross-repository suites run separately when a scoped
`SYSTEMS_RESONANCE_READ_TOKEN` can check out that sibling. Local integrated
validation should continue to use the complete `no-model` stage when both
repositories are present.

### System Resonance G3R producer-conformance dry run

G3R is a two-group, permanently excluded producer and direct-replay dry run.
It writes separate observer, target, and baseline-private record families plus a
pre-generation split lock, FLOP ledger, source provenance, operation telemetry,
and a hash-complete manifest. The package is staged and validated before an
atomic outside-Git publication. It does not train a shortcut, open a primary or
replication split, or establish reducibility, resonance, metric validity,
scaling, or allometry. Canonical SNO v0 values are used only to test the frozen
ordered-vector plumbing; formal-v1 and domain-validity claims remain blocked.

```sh
G3R_REPORT_DIR="$(mktemp -d /tmp/ng-system-resonance-g3r-parent.XXXXXX)/pythia410m-g3r"
uv run ng-build-system-resonance-g3r-dry-run \
  --repo-root . \
  --consumer-repo-root ../systems-resonance \
  --protocol ../systems-resonance/protocols/neural-geometry-pythia410m-prospective-dry-run.v0.1.json \
  --output-dir "$G3R_REPORT_DIR" \
  --hf-hub-cache $NG_LAB_ROOT/cache/huggingface/hub \
  --device cpu
uv run ng-validate-system-resonance-g3r-dry-run \
  --repo-root . \
  --consumer-repo-root ../systems-resonance \
  --protocol ../systems-resonance/protocols/neural-geometry-pythia410m-prospective-dry-run.v0.1.json \
  --package-dir "$G3R_REPORT_DIR" \
  --verify-replay \
  --hf-hub-cache $NG_LAB_ROOT/cache/huggingface/hub \
  --device cpu \
  --output "${G3R_REPORT_DIR}-producer-validation.json"
uv run pytest tests/test_system_resonance_g3r.py -q
```

The structural validator returns exit `2` when a claim-blocking conformance
gate fails and exit `1` for invalid execution. Warnings remain reportable and
do not erase component-level findings. A dirty producer worktree is visible but
does not fail the E1 dry run when the exact source files and status are hashed;
a later commit must still preserve those source hashes before G4 planning. A
failed build publishes no package, removes its private staging directory, and
retains a small `*.failure.json` receipt beside the requested output path. Build
and validation commands refuse to overwrite existing outputs.

### System Resonance G4 runner conformance

The G4 runner-conformance surface is synthetic-only. It exercises the frozen
four-vector affine-ridge algorithm, penalty selection, direct replay, controls,
cost-formula emission, telemetry redaction, and exact package validation. It
does not load a model, read G4 neural records, open a held-out scientific split,
or authorize a G4 execution.

```sh
G4_CONFORMANCE_DIR="$(mktemp -d /tmp/ng-system-resonance-g4-conformance-parent.XXXXXX)/package"
uv run ng-build-system-resonance-g4-runner-conformance \
  --repo-root . \
  --consumer-repo-root ../systems-resonance \
  --contract ../systems-resonance/protocols/neural-geometry-pythia410m-g4-runner-conformance.v0.1.json \
  --output-dir "$G4_CONFORMANCE_DIR"
uv run ng-validate-system-resonance-g4-runner-conformance \
  --repo-root . \
  --consumer-repo-root ../systems-resonance \
  --contract ../systems-resonance/protocols/neural-geometry-pythia410m-g4-runner-conformance.v0.1.json \
  --package-dir "$G4_CONFORMANCE_DIR"
uv run pytest tests/test_system_resonance_g4_conformance.py -q
cd ../systems-resonance
uv run --locked system-resonance-validate-neural-shortcut-runner-conformance \
  --contract protocols/neural-geometry-pythia410m-g4-runner-conformance.v0.1.json \
  --producer-repo-root ../neural-geometry \
  --package-dir "$G4_CONFORMANCE_DIR"
```

The producer and consumer recompute the deterministic numerical result and
cost formulas independently. A passing package resolves only the runner-
implementation conformance blocker. The complete model byte attestation is now
resolved separately; clean merged source commits, byproduct lineage
eligibility, a new execution-binding protocol, and explicit one-shot
authorization remain unresolved. Synthetic recovery is
not a G4 result, and a valid synthetic non-recovery result is retained with
continuous errors and controls rather than treated as an execution failure.

### System Resonance G5 localization-runner conformance

The G5 conformance surface implements and tests the generic source-to-target
layer replay, final-versus-penultimate observer selection, unchanged G4 v0.4
affine map, four frozen controls, cell-specific cost accounting, and
independent classification for the exact nine-cell, 26-opened-group,
234-observation v0.4 design. The v0.2 design validator remains reachable only by
explicit schema dispatch for historical conformance replay. It reads only the
frozen design and committed reduced G4 v0.4 reference artifacts. It neither
loads Pythia nor generates neural observations, opens replication, evaluates a
scientific gate, fits a map, or authorizes localization execution.

```sh
G5_CONFORMANCE_DIR="$(mktemp -d /tmp/ng-system-resonance-g5-conformance-parent.XXXXXX)/package"
uv run ng-build-system-resonance-g5-runner-conformance \
  --repo-root . \
  --consumer-repo-root ../systems-resonance \
  --protocol ../systems-resonance/protocols/neural-geometry-pythia410m-g5-fixed-map-localization-preregistration.v0.4.json \
  --output-dir "$G5_CONFORMANCE_DIR"
uv run ng-validate-system-resonance-g5-runner-conformance \
  --consumer-repo-root ../systems-resonance \
  --protocol ../systems-resonance/protocols/neural-geometry-pythia410m-g5-fixed-map-localization-preregistration.v0.4.json \
  --package-dir "$G5_CONFORMANCE_DIR"
uv run pytest tests/test_system_resonance_g5_localization.py -q
```

A passing package is E1 software conformance only. Synthetic cell labels are
deliberately non-scientific and cannot be interpreted as localization,
transfer, scaling, allometry, mechanism, resonance, or operational-savings
evidence. The next claim-bearing boundary requires merged producer and consumer
sources, an independent Systems Resonance package validator, a new source-bound
execution protocol, and explicit one-shot authorization. The four sealed
letters-family replication groups remain unopened.

### System Resonance G5 scientific producer entrypoint

On 2026-12-25 the owner-authorized G5 v0.5 one-shot (`pythia410m-g5-localization-20261225-v0.5`) was executed once on the M5 Pro. It completed with a valid aggregate-only package (`g5-scientific-cd9be85b-b3e1-47f0-955f-ab5dc7cbeb9a`), exit status `2`, and zero eligible final-token candidate cells (4 `control_equivalent_neighbor`, 5 `partial_or_heterogeneous_neighbor`; every cell failed the frozen predictive gate with `2/6` groups within `0.50`, `1/6` for the observer ablation). The one-shot is consumed and retry under v0.5 is forbidden. A payload-free diagnosis found the cause: G5 record generation used the legacy G3R v0 proxy adapter (`[PS, SO, LGD, PSE]`, with `LGD == PSE` in all 234 records) instead of the formal-v1 G4 vector (`[PSE_v1, Spearman_fidelity, LGD_v1, neighbor_edge_recall]`) that the frozen G4 map and normalizer were fit on. The v0.6 successor protocol wires `formal_v1_metric_vector_at_token` and adds a fail-closed metric-metadata guard. See [`reviews/g5-v05-localization-result-review-2026-12-25.md`](reviews/g5-v05-localization-result-review-2026-12-25.md) and the diagnosis at `$NG_LAB_ROOT/reports/2026-12-25-g5-v05-metric-basis-diagnosis/`.

On 2026-12-25 the owner-authorized G5 v0.6 one-shot (`pythia410m-g5-localization-20261225-v0.6`) was executed once on the M5 Pro in the formal-v1 basis. It completed with exit status `0` and a valid aggregate-only package (`g5-scientific-794b42f1-74ec-4ad8-8a91-abc6fe765f03`): 7 of 9 cells are `candidate_fixed_map_neighbor`, 1 is `predictive_only_neighbor`, and 1 is `partial_or_heterogeneous_neighbor`; all 16 checks pass and the 4 sealed replication groups remain sealed. The one-shot is consumed and retry under v0.6 is forbidden. See [`reviews/g5-v06-localization-result-review-2026-12-25.md`](reviews/g5-v06-localization-result-review-2026-12-25.md).

`ng-run-system-resonance-g5-localization` is the separate model-capable
producer for a future source-bound G5 execution. Its presence is E1 software
instrumentation, not execution authority. The command requires the v0.6 design
preregistration (`b9bbd4cb...`), rejects the retired v0.2 design and v0.3
readiness preflight, preserves the consumed and failed v0.4 one-shot
(`pythia410m-g5-localization-20261224-v0.4`, authorization consumed, no retry
under v0.4) and the consumed v0.5 one-shot
(`pythia410m-g5-localization-20261225-v0.5`, completed with zero candidate
cells, no retry under v0.5) as hash-bound predecessors, consumes the blocked
Systems Resonance consumer execution binding v0.6 as its readiness predecessor,
requires a future armed v0.6 execution protocol and matching preflight receipt,
revalidates the complete eight-file model snapshot before deserialization, writes the one-shot
attempt receipt before calling the model loader, and excludes all sealed
replication assignments. A successful execution would publish exactly 234
records (26 opened groups x 9 cells), nine independent cell results,
cell-specific FLOP estimates, provenance, telemetry, and conformance checks
atomically outside Git without persisting prompts, logits, or hidden states.
The forward pass omits any 2D `position_ids` override so layer-12/layer-24
anchor parity against G4 v0.4 holds at `0.00e+00`.

The implementation path is validated with a fake Pythia-shaped runtime only:

```sh
uv run pytest \
  tests/test_system_resonance_g5_execution.py \
  tests/test_system_resonance_g5_localization.py -q
```

The production command below is a future interface contract, not a currently
authorized command. Do not invoke it until the producer and independent
Systems Resonance consumer are merged, a v0.6 protocol binds their exact source
commits and hashes, the v0.6 preflight validates the exact absent paths, and a
separate explicit one-shot authorization is recorded.

```sh
uv run ng-run-system-resonance-g5-localization \
  --repo-root . \
  --consumer-repo-root ../systems-resonance \
  --protocol ../systems-resonance/protocols/neural-geometry-pythia410m-g5-fixed-map-localization-execution.v0.6.json \
  --design-protocol ../systems-resonance/protocols/neural-geometry-pythia410m-g5-fixed-map-localization-preregistration.v0.6.json \
  --readiness-protocol ../systems-resonance/protocols/neural-geometry-pythia410m-g5-fixed-map-localization-execution.v0.6.json \
  --preflight /outside-git/g5-scientific-v0.6/preflight.json \
  --attestation-contract ../systems-resonance/protocols/neural-geometry-pythia410m-model-snapshot-attestation.v0.1.json \
  --attestation-package /outside-git/pythia410m-model-snapshot-attestation-v0.1 \
  --hf-hub-cache $NG_LAB_ROOT/cache/huggingface/hub \
  --output-dir /outside-git/g5-scientific-v0.6/package \
  --attempt-receipt /outside-git/g5-scientific-v0.6/attempt.json \
  --failure-receipt /outside-git/g5-scientific-v0.6/failure.json
uv run ng-validate-system-resonance-g5-localization-package \
  --consumer-repo-root ../systems-resonance \
  --protocol ../systems-resonance/protocols/neural-geometry-pythia410m-g5-fixed-map-localization-execution.v0.6.json \
  --design-protocol ../systems-resonance/protocols/neural-geometry-pythia410m-g5-fixed-map-localization-preregistration.v0.6.json \
  --package-dir /outside-git/g5-scientific-v0.6/package
```

A completed package retains every positive, partial, null, negative,
heterogeneous, and control-equivalent cell. Exit status `2` means no eligible
final-token candidate cell was found; it is a completed result and does not
authorize a retry. The package can support only an exact inherited finite-
roster E2 localization result. It cannot establish fresh-prompt transfer,
scaling, allometry, mechanism, resonance, measured operational savings, atlas
admission, or product readiness.

### Inkling-2-Mini formal-v1 observer experiment set

The Inkling-2-Mini experiment set adapts the formal-v1 G4/G5 observer-frame line to the MLX-quantized `Inkling-2-Mini-oQ4e-mtp` checkpoint served by oMLX 0.8.9 on the M1 Max. The payload-free contract at `protocols/measurement_contracts/neural_geometry_inkling2_mini_experiment_set_v1.json` freezes the 15 checkpoint file SHA-256 digests, oMLX/MLX runtime versions, the 48-visit Inkling2 loop schedule (6 prelude + 3 x 12 core + 6 coda visits plus final readout at index 48), the visit-capture semantics (partial block sum entering each layer visit), the formal-v1 metric basis `[PSE_v1, Spearman_fidelity, LGD_v1, neighbor_edge_recall]`, the doubled nine-cell visit grid, the G4 v0.4 26-group opened roster with four sealed `letters` replication groups, and all-false execution authorization.

```sh
uv run pytest tests/test_inkling2_observer.py tests/test_inkling2_experiment_contract.py -q
uv run python -m neural_geometry.inkling2_experiment_contract \
  --contract protocols/measurement_contracts/neural_geometry_inkling2_mini_experiment_set_v1.json
```

Routine validation does not import MLX/oMLX, load model weights, or execute a model. A separately run metadata-only probe on the M1 Max (2026-12-26) loaded the checkpoint through `omlx.patches.inkling2.vlm.load`, captured visits 24 and 48 for all 26 opened groups (741 prompts, 113.2 s forward time, about 15.5 GB active MLX memory), and produced finite formal-v1 vectors for every group with zero `LGD_v1 == PSE_v1` rows. The probe report is outside Git at `$NG_LAB_ROOT/reports/2026-12-26-inkling2-mini-formal-v1-probe/probe_report.json`. This is harness evidence only; no Inkling G4/G5 scientific run or claim is authorized by this contract.

The current guarded one-shot execution protocol is `protocols/measurement_contracts/neural_geometry_inkling2_mini_execution_protocol_v2.json` (canonical SHA-256 `ed52c58e12aedf31c23abb97ca111acf60d41c38ffe20b50a905d36c09b47954`). It supersedes the consumed v1 protocol (`ec6bfaf7...`) and binds the experiment-set contract, the 26-group roster, the nine-cell grid, the formal-v1 metric basis, permutation and tolerance gates, and the reserved run ID `pythia410m-inkling2-mini-localization-20261226-v2`. Its authorization block stays all-false; execution requires the explicit `--authorize-inkling2-experiment-one-shot-v2` flag, which is checked before path resolution, protocol reads, model-directory access, model load, or output creation.

```sh
uv run pytest tests/test_inkling2_observer.py tests/test_inkling2_experiment_contract.py tests/test_inkling2_experiment_runner.py -q
uv run python -m neural_geometry.inkling2_experiment_contract \
  --contract protocols/measurement_contracts/neural_geometry_inkling2_mini_experiment_set_v1.json
uv run python -m neural_geometry.inkling2_experiment_runner --repo-root . \
  --protocol protocols/measurement_contracts/neural_geometry_inkling2_mini_execution_protocol_v2.json \
  --validate-package /outside-git/inkling2-experiment-v2/package
```

The future one-shot command shape (not part of routine validation; writes an atomic outside-Git package and consumes the protocol) is:

```sh
uv run python -m neural_geometry.inkling2_experiment_runner \
  --repo-root . \
  --protocol protocols/measurement_contracts/neural_geometry_inkling2_mini_execution_protocol_v2.json \
  --model-dir ~/.omlx/models/Inkling-2-Mini-oQ4e-mtp \
  --output-dir /outside-git/inkling2-experiment-v2/package \
  --attempt-receipt /outside-git/inkling2-experiment-v2/attempt-receipt.json \
  --failure-receipt /outside-git/inkling2-experiment-v2/failure-receipt.json \
  --authorize-inkling2-experiment-one-shot-v2
```

The runner writes exactly six package files (`inkling2_plan.json`, `inkling2_group_metric_vectors.jsonl`, `inkling2_g4_result.json`, `inkling2_g5_result.json`, `inkling2_summary.json`, `inkling2_manifest.json`) and keeps attempt/failure receipts outside the package. No prompt text, hidden states, logits, or weights are persisted. Exit status `2` means a completed result with no `candidate_fixed_map_neighbor` cell; exit status `0` means at least one candidate cell.

On 2026-12-26 the owner-authorized Inkling-2-Mini v2 one-shot (`pythia410m-inkling2-mini-localization-20261226-v2`) ran once on the M1 Max and published valid package `inkling2-experiment-041b3531-31e3-49d5-b4bc-2ce80da84916`. The fixed deterministic replay verifier accepts the v2 package exactly (`valid: true`, exit status `0`, `group_count = 26`, `cell_count = 9`, `candidate_final_token_cell_count = 9`). The nominal G4-style result is identical to v1's corrected analysis (`macro_error = 0.392484`, `4/6` groups within `0.50`, target-permutation `p = 0.000999`, coupled family-block permutation `p = 0.001998`, `g4_confirmatory_pass = true`) and all nine G5-style cells are `candidate_fixed_map_neighbor`. Retry under v2 is forbidden; the four sealed `letters` replication groups remain sealed. See [`reviews/inkling2-mini-g4-g5-v2-result-review-2026-12-26.md`](reviews/inkling2-mini-g4-g5-v2-result-review-2026-12-26.md).

On 2026-12-26 the owner-authorized Inkling-2-Mini one-shot (`pythia410m-inkling2-mini-localization-20261226-v1`) ran once on the M1 Max and published valid package `inkling2-experiment-a490c9cb-62cb-4030-b93c-234652f97053`: the nominal G4-style test passed (`macro_error = 0.392484 <= 0.50`, `4/6` groups within `0.50`, persistence `0.620569`, training mean `0.539475`, flat ablation `0.522890`, target-permutation `p = 0.000999`, coupled family-block permutation `p = 0.001998`) and all nine G5-style cells were classified `candidate_fixed_map_neighbor`. The as-executed package recorded a pre-fix coupled-null value (`0.137862`); the corrected replay from the same aggregate vectors is preserved outside Git and recorded in the review. The one-shot is consumed and retry under this protocol is forbidden. The four sealed `letters` replication groups remain sealed. See [`reviews/inkling2-mini-g4-g5-result-review-2026-12-26.md`](reviews/inkling2-mini-g4-g5-result-review-2026-12-26.md).

### Inkling-2-Mini Model Atlas and guarded full-model capture

The Inkling Model Atlas is a metadata-only Neural Atlas surface for `Inkling-2-Mini-oQ4e-mtp`. `src/neural_geometry/inkling2_model_catalog.py` freezes the complete architecture and module inventory derived from the frozen `config.json` (SHA-256 `748bb4b8…`) and `model.safetensors.index.json` (SHA-256 `b4004624…`): 24 text layers in four attention-residual blocks, 48 layer visits plus the final-norm readout at visit 48, 20 sliding-window and 4 full-attention layers (`5, 11, 17, 23`), 128 routed experts (top-8), loop core `6..17` repeated three times, 23-layer vision tower, 3-layer DSpark MTP draft, oQ4e mixed quantization, and exact per-layer/per-family tensor and stored-byte aggregates (1,152 tensors, 16,847,362,336 stored bytes). It loads no weights and imports no MLX.

`protocols/product_contracts/neural_atlas_inkling2_model_atlas_v1.json` (canonical SHA-256 `563879e5…`) freezes the `sno.neural_atlas_inkling2_model_atlas.v1` read model. `src/neural_geometry/neural_atlas_inkling2_model_atlas.py` ingests the exact preserved six-file v2 aggregate-only package from outside Git, binds every one of the 49 visit states and 24 layers with source bindings and SHA-256 digests, attaches the stored G4 nominal gate and the nine G5 cells without recomputation, and renders a self-contained offline HTML instrument with an evidence inspector and table equivalents. Exactly 11 visit states (`8, 12, 16, 20, 24, 28, 32, 36, 40, 44, 48`) are `MEASURED_AGGREGATE_PRESENT`; the other 38 are explicitly `NOT_MEASURED` and are never imputed. The package is an exact four-file outside-Git set (`inkling2_model_atlas_read_model.json`, `index.html`, `validation.json`, `manifest.json`); the frozen seven-route Neural Atlas bundle and its snapshot digests are unchanged. The surface preserves the exact finite-roster E2 ceiling and establishes no cross-model transfer, fresh-prompt generalization, replication, scaling, allometry, mechanism, resonance, measured operational savings, atlas admission, or product readiness.

The capture interface is separately guarded and fail-closed. `protocols/measurement_contracts/neural_geometry_inkling2_model_atlas_capture_protocol_v1.json` (canonical SHA-256 `213afc5d…`) reserves run ID `pythia410m-inkling2-mini-model-atlas-capture-20261227-v1`, keeps every authorization flag false, binds the consumed v1/v2 one-shots as no-retry predecessors, and declares an aggregate-only four-file package over all 49 visit states for the 26 opened groups (the four `letters` replication groups remain sealed). `src/neural_geometry/inkling2_model_atlas_capture.py` refuses before any path, protocol, model-directory, or model access unless `--authorize-inkling2-model-atlas-capture-one-shot` is present. No live capture has been attempted; routine tests use a fake runtime only.

```sh
uv run pytest tests/test_inkling2_model_catalog.py tests/test_neural_atlas_inkling2_model_atlas.py tests/test_inkling2_model_atlas_capture.py -q
uv run ng-validate-inkling2-model-catalog
uv run ng-run-inkling2-model-atlas-capture --validate-protocol
uv run ng-build-neural-atlas-inkling2-model-atlas \
  --repo-root . \
  --inkling2-package-dir /outside-git/inkling2-v2/package \
  --output-dir /outside-git/inkling2-model-atlas
uv run ng-validate-neural-atlas-inkling2-model-atlas \
  --repo-root . \
  --package-dir /outside-git/inkling2-model-atlas \
  --inkling2-package-dir /outside-git/inkling2-v2/package
```

The full-model capture is intentionally excluded from every repository validation stage. Its v1 one-shot was executed once on the M1 Max on 2026-12-27 and failed with `ValueError: metric fidelity is undefined for constant distance ranks` at group 7 (`compass_octants_shuffled_labels_v0`, visit 0 has identical unit states and therefore constant distance ranks). No package was published; the authorization is consumed and the v1 protocol must not be rerun. The preserved failure review is [`reviews/inkling2-model-atlas-capture-failure-review-2026-12-27.md`](reviews/inkling2-model-atlas-capture-failure-review-2026-12-27.md). A successor protocol v2 with explicit abstention for degenerate visit states and a fresh separate one-shot authorization is required. The historical command shape is:

```sh
uv run ng-run-inkling2-model-atlas-capture \
  --repo-root . \
  --output-dir /outside-git/inkling2-model-atlas-capture/package \
  --attempt-receipt /outside-git/inkling2-model-atlas-capture/attempt-receipt.json \
  --failure-receipt /outside-git/inkling2-model-atlas-capture/failure-receipt.json \
  --authorize-inkling2-model-atlas-capture-one-shot
```

The v2 Inkling Model Atlas extends the same contract to a 49-visit capture package. `protocols/product_contracts/neural_atlas_inkling2_model_atlas_v2.json` (canonical SHA-256 `dfe92cc3…`) freezes `sno.neural_atlas_inkling2_model_atlas.v2`. `src/neural_geometry/neural_atlas_inkling2_model_atlas_v2.py` validates and ingests the exact four-file aggregate-only package produced by capture v2 (`sno.inkling2_model_atlas_capture_plan.v2` etc.), maps all 49 visit states (`0..48`) and all 24 layers with explicit `MEASURED_AGGREGATE_PRESENT`, `ABSTAINED_IDENTICAL_UNIT_STATES`, `ABSTAINED_CONSTANT_DISTANCE_RANKS`, or `NOT_MEASURED` states (abstained and unmeasured values are never imputed), cross-checks the 11 overlapping visits against the preserved v2 experiment package, and computes declared loop-pass diagnostics (`sno.inkling2_loop_dynamics_diagnostic.v1`) for layers `6..17`: per-transition RMS vector differences over usable measured group pairs (0→1, 1→2, 0→2), per-metric mean/max absolute deltas, explicit abstention status when no group pair is measurable, and the visits-6/18/30 identical-prelude invariance check. Loop dynamics are descriptive only (`diagnostic_only: true`, `claim_upgrade: false`, `gate_effect: "none"`) and are not a convergence theorem, fixed-point claim, or mechanism claim. The v2 surface does not change the frozen seven-route Neural Atlas bundle and adds no scientific claim. The deeper module-tap observer design is documented in [`plans/inkling2-module-tap-contract-2026-12-27.md`](plans/inkling2-module-tap-contract-2026-12-27.md) as contract design only.

```sh
uv run pytest tests/test_neural_atlas_inkling2_model_atlas_v2.py tests/test_neural_atlas_inkling2_model_atlas.py tests/test_inkling2_model_atlas_capture.py tests/test_inkling2_model_catalog.py -q
uv run ng-build-neural-atlas-inkling2-model-atlas-v2 \
  --repo-root . \
  --inkling2-package-dir /outside-git/inkling2-v2/package \
  --capture-package-dir /outside-git/inkling2-model-atlas-capture/package \
  --output-dir /outside-git/inkling2-model-atlas-v2
uv run ng-validate-neural-atlas-inkling2-model-atlas-v2 \
  --repo-root . \
  --package-dir /outside-git/inkling2-model-atlas-v2 \
  --inkling2-package-dir /outside-git/inkling2-v2/package \
  --capture-package-dir /outside-git/inkling2-model-atlas-capture/package
```

The v2 build and validate commands are payload-free software surfaces. They do not create a capture package, authorize or execute a live capture, or upgrade any claim; the full-model capture remains fail-closed until a separate explicit one-shot authorization.

The successor full-model capture protocol v2 is `protocols/measurement_contracts/neural_geometry_inkling2_model_atlas_capture_protocol_v2.json` (canonical SHA-256 `608d3ab8…`, reserved run ID `pythia410m-inkling2-mini-model-atlas-capture-20261227-v2`). It supersedes the consumed and failed v1 capture protocol (`213afc5d…`) and adds explicit per-group/per-visit abstention: if unit states are identical after mean aggregation or observed pairwise cosine distances are constant/non-positive, the visit records `ABSTAIN_IDENTICAL_UNIT_STATES` or `ABSTAIN_CONSTANT_DISTANCE_RANKS` with no vector and no scale fit instead of computing a spurious vector or aborting. `src/neural_geometry/inkling2_model_atlas_capture_v2.py` implements the protocol validator, the abstention-aware 49-visit capture, the authorization-first refusal before any path/model access, attempt/failure receipts, and exact four-file package validation. The v2 read model accepts ABSTAINED visit states and keeps them visible as explicit abstentions.

```sh
uv run pytest tests/test_inkling2_model_atlas_capture_v2.py tests/test_neural_atlas_inkling2_model_atlas_v2.py tests/test_project_governance.py tests/test_validate_stage.py -q
uv run ng-run-inkling2-model-atlas-capture-v2 --validate-protocol
```

The v2 capture one-shot was executed once on the M1 Max on 2026-12-27 (`2026-12-27T22:50:00.512907Z` → `2026-12-27T23:01:14.349546Z`) and **succeeded**, publishing valid aggregate-only capture package `inkling2-model-atlas-capture-e8696a3d-bd6a-4b30-bed4-8b079ad5c998`: 26 groups × 49 visit states, `1,250` `MEASURED_VECTOR`, `24` `ABSTAIN_IDENTICAL_UNIT_STATES` (visit 0 for the 24 groups with identical final-token template tuples), determinism `0.0`, no package failure. The authorization is consumed and retry under the v2 capture protocol is forbidden. The v2 Inkling Model Atlas was then built and validated outside Git from that capture package plus the preserved v2 experiment package (`valid: true`, 24 layers, 49 visits, 0 not measured, 9 G5 cells, loop dynamics with identical-prelude `0.0`, overlap diff `0.0`). See [`reviews/inkling2-model-atlas-capture-v2-result-review-2026-12-27.md`](reviews/inkling2-model-atlas-capture-v2-result-review-2026-12-27.md). The live capture is excluded from every repository validation stage; the historical command shape is:

```sh
uv run ng-run-inkling2-model-atlas-capture-v2 \
  --repo-root . \
  --output-dir /outside-git/inkling2-model-atlas-capture-v2/package \
  --attempt-receipt /outside-git/inkling2-model-atlas-capture-v2/attempt-receipt.json \
  --failure-receipt /outside-git/inkling2-model-atlas-capture-v2/failure-receipt.json \
  --authorize-inkling2-model-atlas-capture-one-shot-v2
```

The Inkling-2-Mini module-tap observer protocol is `protocols/measurement_contracts/neural_geometry_inkling2_module_tap_capture_protocol_v1.json` (canonical SHA-256 `1e466733…`, reserved run ID `pythia410m-inkling2-mini-module-tap-capture-20261227-v1`, authorization flag `--authorize-inkling2-module-tap-capture-one-shot`, all authorization flags false). It captures `visit_entry`, `post_attention` (the `residual` returned by `Inkling2Layer._post_attn`), and `post_mlp` (the layer output returned by `Inkling2Layer._post_mlp`) for visits `0..47` plus the visit-48 readout: `145` tap-visits per group across the 26 opened groups. `src/neural_geometry/inkling2_module_tap_runtime.py` implements a reversible in-memory overlay of the oMLX `Inkling2Layer` class `__call__` and instance `_post`/`_post_compiled`/`_post_exact` attributes; it modifies no oMLX file and keeps the eight frozen patch digests unchanged. `src/neural_geometry/inkling2_module_tap_capture.py` implements the guarded runner and exact four-file aggregate-only package using `ABSTAIN_IDENTICAL_UNIT_STATES` / `ABSTAIN_CONSTANT_DISTANCE_RANKS` / `NOT_APPLICABLE_FINAL_READOUT` states (no imputation). `src/neural_geometry/inkling2_module_tap_diagnostics.py` computes 48 visit × 3 sub-block transitions (`visit_entry→post_attention`, `post_attention→post_mlp`, `visit_entry→post_mlp`), 12 loop-core layers × 3 taps × 3 pass transitions, the sliding-window vs full-attention summary (40 vs 8 visits), the visits 6/18/30 identical-prelude check per tap, and the `post_mlp(v) == visit_entry(v+1)` wiring check over 45 continuing visits. All diagnostics are `diagnostic_only: true`, `claim_upgrade: false`, `gate_effect: "none"`. The live tap capture has not been authorized or executed; routine tests use a fake layer class only. The research synthesis linking these taps to Goodfire's neuron-based attention results on Inkling-2-Mini is [`plans/inkling2-module-taps-and-neuron-basis-research-2026-12-27.md`](plans/inkling2-module-taps-and-neuron-basis-research-2026-12-27.md).

```sh
uv run pytest tests/test_inkling2_module_tap_runtime.py tests/test_inkling2_module_tap_capture.py tests/test_inkling2_module_tap_diagnostics.py -q
uv run ng-run-inkling2-module-tap-capture --validate-protocol
uv run ng-run-inkling2-module-tap-capture --repo-root . --validate-package /outside-git/inkling2-module-tap-capture/package
uv run ng-diagnose-inkling2-module-taps --repo-root . --package-dir /outside-git/inkling2-module-tap-capture/package
```

The module-tap one-shot was executed once on the M1 Max on 2026-12-28 UTC (`2026-12-28T00:33:03Z` → `2026-12-28T00:51:53Z`) and **succeeded**, publishing valid aggregate-only package `inkling2-module-tap-capture-2a7d4f41-a562-4dfd-9c05-f28b7a0745a4`: 26 groups × 145 tap-visits, 3,746 `MEASURED_VECTOR`, 24 `ABSTAIN_IDENTICAL_UNIT_STATES`, 52 `NOT_APPLICABLE_FINAL_READOUT`, determinism `0.0`. The authorization is consumed and retry under the v1 module-tap protocol is forbidden. See [`reviews/inkling2-module-tap-capture-result-review-2026-12-27.md`](reviews/inkling2-module-tap-capture-result-review-2026-12-27.md). The command is excluded from every repository validation stage; its historical command shape is:

```sh
uv run ng-run-inkling2-module-tap-capture \
  --repo-root . \
  --output-dir /outside-git/inkling2-module-tap-capture/package \
  --attempt-receipt /outside-git/inkling2-module-tap-capture/attempt-receipt.json \
  --failure-receipt /outside-git/inkling2-module-tap-capture/failure-receipt.json \
  --authorize-inkling2-module-tap-capture-one-shot
```

### Inkling-2-Mini module-tap/routing v2 and Inkling Model Atlas v3

The long-context prompt family is frozen in `protocols/measurement_contracts/neural_geometry_inkling2_long_context_prompt_family_v1.json` (canonical SHA-256 `191d2def…`), binding `long_context_compass_cycle_v0` and `long_context_compass_cycle_shuffled_labels_v0` (2 × 8 prompts, `1,381–1,383` Inkling tokens each; every prompt exceeds the `1024`-token sliding window and places its concept label near the start). `src/neural_geometry/inkling2_long_context_prompt_family.py` validates the family, including optional exact tokenizer verification when `--tokenizer` points at a local `tokenizer.json`.

The successor capture protocol `protocols/measurement_contracts/neural_geometry_inkling2_module_tap_capture_protocol_v2.json` (canonical SHA-256 `99116cfb…`, reserved run ID `pythia410m-inkling2-mini-module-tap-capture-20261227-v2`, authorization flag `--authorize-inkling2-module-tap-capture-one-shot-v2`) adds the `moe_routing` aggregate tap (final-token top-8-of-128 selection counts, shares, mean router weights, top-8 entropy) and binds the long-context family. `src/neural_geometry/inkling2_module_tap_runtime_v2.py` patches `Inkling2Layer` and `Inkling2MoE.route` in memory only; `src/neural_geometry/inkling2_module_tap_capture_v2.py` implements the authorization-first guarded capture and exact four-file package validation. The v2 one-shot was executed once on the M1 Max on 2026-12-28 UTC (`02:02:32Z` → `02:14:20Z`) and SUCCEEDED: package `inkling2-module-tap-capture-fee7a937-72f8-4c4e-991d-c7af4b81a530`, 2 groups × 193 tap-visits, 285 measured vectors, 5 visit-0 identically-abstained vectors, 4 not-applicable final-readout cells, 768 routing observations, determinism 0.0, `all_prompts_exceed_sliding_window: true`. The authorization is consumed and retry under v2 is forbidden. Diagnostics v2 (`sno.inkling2_module_tap_diagnostics.v2`) were computed on the M5 Max; see [`reviews/inkling2-module-tap-routing-capture-v2-result-review-2026-12-27.md`](reviews/inkling2-module-tap-routing-capture-v2-result-review-2026-12-27.md).

`src/neural_geometry/inkling2_module_tap_diagnostics_v2.py` consumes a capture v2 package and reports long-context coverage, sub-block transitions, loop-pass transitions, attention-kind summaries, identical-prelude and cross-tap identity checks, and per-visit MoE routing summaries (top experts, entropy, load concentration). It is diagnostic only.

The v3 Inkling Model Atlas (`protocols/product_contracts/neural_atlas_inkling2_model_atlas_v3.json`, canonical SHA-256 `0a89a232…`) adds the executed module-tap capture package and diagnostics to the metadata-only v2 Atlas. `src/neural_geometry/neural_atlas_inkling2_model_atlas_v3.py` ingests the real v2 experiment package, the full-model capture v2 package, and the module-tap capture v1 package, validates them, renders the offline HTML instrument, and writes an exact four-file outside-Git package. `src/neural_geometry/neural_atlas_folio_export.py` accepts both v2 and v3 read models.

```sh
uv run pytest tests/test_inkling2_long_context_prompt_family.py tests/test_inkling2_module_tap_runtime_v2.py tests/test_inkling2_module_tap_capture_v2.py tests/test_neural_atlas_inkling2_model_atlas_v3.py tests/test_neural_atlas_folio_export.py -q
uv run ng-validate-inkling2-long-context-prompt-family --repo-root .
uv run ng-run-inkling2-module-tap-capture-v2 --validate-protocol
uv run ng-run-inkling2-module-tap-capture-v2 --repo-root . --validate-package /outside-git/inkling2-module-tap-capture-v2/package
uv run ng-diagnose-inkling2-module-taps-v2 --repo-root . --package-dir /outside-git/inkling2-module-tap-capture-v2/package
uv run ng-build-neural-atlas-inkling2-model-atlas-v3 \
  --repo-root . \
  --inkling2-package-dir /outside-git/inkling2-v2/package \
  --capture-package-dir /outside-git/inkling2-model-atlas-capture-v2/package \
  --module-tap-package-dir /outside-git/inkling2-module-tap-capture/package \
  --output-dir /outside-git/inkling2-model-atlas-v3
uv run ng-validate-neural-atlas-inkling2-model-atlas-v3 \
  --repo-root . \
  --package-dir /outside-git/inkling2-model-atlas-v3 \
  --inkling2-package-dir /outside-git/inkling2-v2/package \
  --capture-package-dir /outside-git/inkling2-model-atlas-capture-v2/package \
  --module-tap-package-dir /outside-git/inkling2-module-tap-capture/package
```

The neuron/head-level tap engineering plan is [`plans/inkling2-neuron-and-head-tap-engineering-plan-2026-12-27.md`](plans/inkling2-neuron-and-head-tap-engineering-plan-2026-12-27.md).

### Inkling Model Atlas v4 (long-context module taps and MoE routing)

The v4 Inkling Model Atlas (`protocols/product_contracts/neural_atlas_inkling2_model_atlas_v4.json`, canonical SHA-256 `cf8ee432…`) is a metadata-only superset of v3 that adds the executed long-context module-tap/routing capture v2 package (`inkling2-module-tap-capture-fee7a937-72f8-4c4e-991d-c7af4b81a530`) and its diagnostics v2. It retains the v2 experiment package, the 49-visit full-model capture v2 package, and the 26-group module-tap v1 package. The long-context family is 16 prompts of `1,381–1,383` Inkling tokens (all above the `1024`-token sliding window) with `285` measured vectors, `5` visit-0 `ABSTAIN_IDENTICAL_UNIT_STATES`, `4` not-applicable final-readout cells, and `768` MoE routing observations. `src/neural_geometry/neural_atlas_inkling2_model_atlas_v4.py` implements the contract validation, read-model builder/validator, offline HTML renderer with a **Long-context module taps and MoE routing** section, exact four-file package writer/loader, and CLIs. `src/neural_geometry/neural_atlas_folio_export.py` accepts v2, v3, and v4 read models (v4 `atlas_id = inkling2-mini-oq4e-mtp-v4-folio-spine`). All diagnostics are descriptive only (`claim_upgrade: false`, `gate_effect: "none"`) and add no scientific claim.

```sh
uv run pytest tests/test_neural_atlas_inkling2_model_atlas_v4.py tests/test_neural_atlas_inkling2_model_atlas_v3.py tests/test_neural_atlas_folio_export.py tests/test_project_governance.py tests/test_validate_stage.py -q
uv run ng-build-neural-atlas-inkling2-model-atlas-v4 \
  --repo-root . \
  --inkling2-package-dir /outside-git/inkling2-v2/package \
  --capture-package-dir /outside-git/inkling2-model-atlas-capture-v2/package \
  --module-tap-package-dir /outside-git/inkling2-module-tap-capture/package \
  --long-context-tap-package-dir /outside-git/inkling2-module-tap-capture-v2/package \
  --output-dir /outside-git/inkling2-model-atlas-v4
uv run ng-validate-neural-atlas-inkling2-model-atlas-v4 \
  --repo-root . \
  --package-dir /outside-git/inkling2-model-atlas-v4 \
  --inkling2-package-dir /outside-git/inkling2-v2/package \
  --capture-package-dir /outside-git/inkling2-model-atlas-capture-v2/package \
  --module-tap-package-dir /outside-git/inkling2-module-tap-capture/package \
  --long-context-tap-package-dir /outside-git/inkling2-module-tap-capture-v2/package
```

### Inkling-2-Mini neuron- and head-level tap capture v3

The v3 capture protocol `protocols/measurement_contracts/neural_geometry_inkling2_module_tap_capture_protocol_v3.json` (canonical SHA-256 `29a639ba…`, file SHA-256 `004f386e…`, reserved run ID `pythia410m-inkling2-mini-module-tap-capture-20261227-v3`, authorization flag `--authorize-inkling2-module-tap-capture-one-shot-v3`, all authorization flags false) extends the long-context module-tap/routing capture with four aggregate neuron/head taps: `attention_heads` (per-head output norm, gated output norm, gate sigmoid mean, sink logit, q/k/v norms, gated output-norm contribution share, and deterministic rank orders), `expert_contribution` (per-expert selection counts, router and effective weights, output norms across all 128 experts with zeros for unselected), `attention_rows` (per-head final-token reference attention-row entropy, sink probability, top-1/top-5 shares, sliding-window-exceeding mass, attended distance, and a weighted-value-sum equivalence check against the attention output; failed equivalence is recorded as `ABSTAIN_ATTENTION_ROW_EQUIVALENCE_FAILED`), and `mlp_neurons` (per-expert active-neuron counts, activation entropy, global top-16 and per-expert top-5 neuron identities). It retains the three formal-v1 state taps and `moe_routing` aggregates from v2. `src/neural_geometry/inkling2_module_tap_runtime_v3.py` is an in-memory overlay over `Inkling2Layer.__call__`, `_pre`/`_pre_compiled`/`_pre_exact`, `_post`/`_post_compiled`/`_post_exact`, `Inkling2MoE.route`, and the layer module global `_softcapped_swiglu`; it modifies no oMLX patch file. `src/neural_geometry/inkling2_module_tap_capture_v3.py` implements the authorization-first one-shot capture, exact four-file aggregate-only package, deterministic package validation, ingestion, and CLI.

Note: in the installed oMLX 0.8.9 model code, `Inkling2Attention.project` returns `gate` with width `n_heads * head_dim` (`3072`) and `sink` with shape `[batch, tokens, 24]`; the v3 overlay and aggregates follow the code.

```sh
uv run pytest tests/test_inkling2_module_tap_runtime_v3.py tests/test_inkling2_module_tap_capture_v3.py -q
uv run pytest tests/test_inkling2_module_tap_runtime.py tests/test_inkling2_module_tap_runtime_v2.py tests/test_inkling2_module_tap_runtime_v3.py -q
uv run ng-run-inkling2-module-tap-capture-v3 --validate-protocol
uv run ng-run-inkling2-module-tap-capture-v3 --repo-root . --validate-package /outside-git/inkling2-module-tap-capture-v3/package
uv run ng-run-inkling2-module-tap-capture-v3 \
  --repo-root . \
  --model-dir /outside-git/omlx-models/Inkling-2-Mini-oQ4e-mtp \
  --output-dir /outside-git/inkling2-module-tap-capture-v3/package \
  --attempt-receipt /outside-git/inkling2-module-tap-capture-v3/attempt-receipt.json \
  --failure-receipt /outside-git/inkling2-module-tap-capture-v3/failure-receipt.json \
  --authorize-inkling2-module-tap-capture-one-shot-v3
```

The one-shot was executed once on the M1 Max on 2026-12-28 (`06:47:30Z` → `07:00:25Z`, exit `0`) after explicit owner authorization through an OpenChamber approval page, publishing valid aggregate-only package `inkling2-module-tap-capture-21f3d493-1bb7-4f99-9640-10892fe66053`: `285` measured state vectors, `5` visit-0 `ABSTAIN_IDENTICAL_UNIT_STATES`, `4` `NOT_APPLICABLE_FINAL_READOUT`, `480` aggregate observations, `2,304` attention-head observations, `2,280` measured and `24` abstained attention-row head observations (all sliding-window; frozen `0.01` tolerance), `12,288` expert-contribution observations, `96` MLP-neuron visit aggregates and `12,288` expert observations, `768` routing observations, determinism `0.0` over `385` tap-visits. State taps and `moe_routing` are bit-identical to the consumed v2 package. The authorization is consumed and retry under this protocol is forbidden. The capture is also carried by the additive M4 OFS scientific-bundle section `neuronHeadCapture` in `invariantcomputer/fixtures/neural-atlas-bundle.m4-neuron-head.v1.json` (digest profile `OFS_BUNDLE_DIGEST_V1_M4_NEURON_HEAD`, canonical manifest `c5d0f5ce…7a01`). Full evidence: [`reviews/inkling2-neuron-head-tap-capture-v3-result-review-2026-12-28.md`](reviews/inkling2-neuron-head-tap-capture-v3-result-review-2026-12-28.md). Without the flag the CLI refuses before any path or model access and exits 1.

### Inkling-2-Mini position-stratified neuron/head capture v4 and OFS JetStream stream

The v4 capture protocol `protocols/measurement_contracts/neural_geometry_inkling2_module_tap_capture_protocol_v4.json` (canonical SHA-256 `5ce8f4c1…`, file SHA-256 `60875732…`, reserved run ID `pythia410m-inkling2-mini-module-tap-capture-20261228-v4`, authorization flag `--authorize-inkling2-module-tap-capture-one-shot-v4`, all authorization flags false) supersedes the consumed v3 protocol and adds the `position_strata` aggregate tap. It defines 11 bounded position strata per visit: 8 equal-width bins plus `early_label_prefix` (positions 0–31), `window_boundary` (`L-1025`, `L-1024`, `L-1023`), and `final_token` (`L-1`), so 2 groups × 48 visits × 11 strata = 1,056 persisted stratum rows instead of 1,061,376 raw position-visit observations. The new observer frame is `inkling2_loop_oq4e_position_stratified_partial_block_sum_v1`; the 9 tap ids are the v3 eight plus `position_strata`, for 433 tap-visits per group. `src/neural_geometry/inkling2_module_tap_runtime_v4.py` reduces per position inside the in-memory hooks without retaining full per-position tensors. `src/neural_geometry/inkling2_module_tap_capture_v4.py` implements the guarded one-shot CLI, package validation, and `position_strata` aggregation.

The protocol also predeclares the OFS JetStream observation stream: `src/neural_geometry/inkling2_ofs_event_stream.py` emits one `INKLING2_TAP_VISIT_AGGREGATE` event per (prompt, visit) (`768` total) through a bounded queue (`maxsize = 64`, `backpressure_timeout_seconds = 5.0`, policy `ABORT_CAPTURE_FAIL_CLOSED`) to a background publisher using subject `ofs.{environmentId}.{tenantId}.events.{eventType.lower()}` and stream `OFS_{ENVIRONMENT}_{TENANT}` with `Nats-Msg-Id` equal to `eventId`, JetStream acknowledgements required, and an event-chain SHA-256 receipt. The capture aborts fail-closed on backpressure or publish failure. This software has NOT been executed against the model; no v4 one-shot flag has been used.

```sh
uv run pytest tests/test_inkling2_module_tap_runtime_v4.py tests/test_inkling2_module_tap_capture_v4.py tests/test_inkling2_ofs_event_stream.py -q
uv run ng-run-inkling2-module-tap-capture-v4 --validate-protocol
uv run ng-run-inkling2-module-tap-capture-v4 --repo-root . --validate-package /outside-git/inkling2-module-tap-capture-v4/package
uv run ng-run-inkling2-module-tap-capture-v4 \
  --repo-root . \
  --model-dir /outside-git/omlx-models/Inkling-2-Mini-oQ4e-mtp \
  --output-dir /outside-git/inkling2-module-tap-capture-v4/package \
  --attempt-receipt /outside-git/inkling2-module-tap-capture-v4/attempt-receipt.json \
  --failure-receipt /outside-git/inkling2-module-tap-capture-v4/failure-receipt.json \
  --authorize-inkling2-module-tap-capture-one-shot-v4
```

The last command has NOT been run; it requires separate explicit owner one-shot authorization. Without the flag the CLI refuses before any path or model access and exits 1. The planning and gate-alignment record is [`plans/inkling2-per-token-v4-and-ofs-streaming-plan-2026-12-28.md`](plans/inkling2-per-token-v4-and-ofs-streaming-plan-2026-12-28.md) and [`reviews/inkling2-scientific-gate-and-method-alignment-reassessment-2026-12-28.md`](reviews/inkling2-scientific-gate-and-method-alignment-reassessment-2026-12-28.md).

### System Resonance model snapshot byte attestation

The model snapshot attestor streams the exact frozen Pythia 410M cache files as
opaque bytes, checks their roster, symlink containment, stable identities,
complete SHA-256 digests, and Git LFS content addresses, and invokes the
official Hugging Face cache verifier for the frozen revision. It does not load
a model, deserialize weights, access G4 records, or authorize G4 execution.
The package is staged, self-validated, and atomically published outside Git.

```sh
SNAPSHOT_ATTESTATION_DIR="$(mktemp -d /tmp/ng-system-resonance-model-snapshot-attestation-parent.XXXXXX)/package"
uv run ng-build-system-resonance-model-snapshot-attestation \
  --repo-root . \
  --consumer-repo-root ../systems-resonance \
  --contract ../systems-resonance/protocols/neural-geometry-pythia410m-model-snapshot-attestation.v0.1.json \
  --cache-root $NG_LAB_ROOT/cache/huggingface/hub \
  --output-dir "$SNAPSHOT_ATTESTATION_DIR"
uv run ng-validate-system-resonance-model-snapshot-attestation \
  --repo-root . \
  --consumer-repo-root ../systems-resonance \
  --contract ../systems-resonance/protocols/neural-geometry-pythia410m-model-snapshot-attestation.v0.1.json \
  --cache-root $NG_LAB_ROOT/cache/huggingface/hub \
  --package-dir "$SNAPSHOT_ATTESTATION_DIR"
uv run pytest tests/test_system_resonance_model_snapshot_attestation.py -q
```

A valid attestation is software and lineage evidence about cached bytes only.
The reviewed v0.1 run found the exact eight-file Hub roster and stream-hashed
1,824,952,788 bytes in both producer and independent-consumer passes. The
initial cross-environment replay failed closed on a harmless `hf` CLI version
difference; the repaired validator compares semantic verification fields while
retaining both versions for audit. No model or G4 data was opened.
Clean merged producer and consumer commits, a new execution-binding protocol,
lineage adjudication, and explicit one-shot authorization remain separate G4
gates.

### System Resonance G4 one-shot primary runner

`ng-run-system-resonance-g4-primary` is the real 30-record producer for the
frozen affine-ridge trial. It is not authorized merely because the command is
installed. It requires a Systems Resonance v0.3 execution protocol, a valid
outside-Git preflight receipt, the reviewed byte-attestation package, clean
source worktrees, and exact merged implementation hashes. The attempt receipt
is written immediately before model load and consumes the authorization even
if execution later fails. The four replication groups remain unopened.

```sh
uv run ng-run-system-resonance-g4-primary \
  --repo-root . \
  --consumer-repo-root ../systems-resonance \
  --protocol ../systems-resonance/protocols/neural-geometry-pythia410m-affine-ridge-shortcut-trial.v0.3.json \
  --preflight /outside-git/pythia410m-g4-primary-v0.3-preflight.json \
  --attestation-package /outside-git/pythia410m-model-snapshot-attestation-v0.1 \
  --hf-hub-cache $NG_LAB_ROOT/cache/huggingface/hub \
  --output-dir /outside-git/pythia410m-g4-primary-v0.3
```

A valid package retains positive, null, negative, control, attribution, and
cost-limited outcomes. Exit status `2` means the scientific gate did not pass;
it is a completed result, not permission to retry. No transfer, scaling,
allometry, mechanism, global reducibility, resonance, or replication claim is
authorized.

```sh
source scripts/env-neural-geometry.sh
uv run pytest
uv run ng-validate-cluster-manifest tests/fixtures/cluster_manifests/valid_weekday_cluster_v0.json
uv run ng-synthetic-fixture --fixture circle --count 8
uv run ng-synthetic-fixture --fixture line --count 8
uv run ng-synthetic-fixture --fixture tree --count 7
uv run ng-synthetic-fixture --fixture destructive_projection --count 8
uv run ng-synthetic-metric-report --fixture circle --count 8
uv run ng-synthetic-metric-report --fixture line --count 8
uv run ng-synthetic-metric-report --fixture tree --count 7
uv run ng-synthetic-metric-report --fixture destructive_projection --count 8
uv run ng-synthetic-topology-report --fixture circle --count 8
uv run ng-synthetic-topology-report --fixture line --count 8
uv run ng-synthetic-topology-report --fixture tree --count 7
uv run ng-synthetic-topology-report --fixture destructive_projection --count 8
uv run ng-synthetic-topology-summary
uv run pytest tests/test_persistent_homology.py tests/test_behavior_manifold.py tests/test_stack_pin_ledger.py -q
uv run ng-synthetic-experiment-summary
uv run ng-synthetic-sensitivity-summary
uv run ng-validate-sno-metric-adapter --adapter tests/fixtures/sno_metric_adapter/valid_model_facing_adapter_v0.json
uv run ng-build-sno-metric-adapter-from-cyclic --cyclic-summary tests/fixtures/sno_metric_adapter/cyclic_bridge_source_v0.json --metric-bundle-manifest tests/fixtures/sno_metric_adapter/cyclic_metric_bundle_manifest_v0.json --prompt-set-id weekdays_v0 --output /tmp/ng-cyclic-sno-metric-adapter.json
uv run ng-cyclic-sno-metric-adapter-package --metric-bundle tests/fixtures/sno_metric_adapter/cyclic_bridge_source_v0.json --metric-bundle-manifest tests/fixtures/sno_metric_adapter/cyclic_metric_bundle_manifest_v0.json --prompt-set weekdays_v0 --output-dir /tmp/ng-cyclic-sno-metric-adapter-package
uv run ng-validate-cyclic-sno-metric-adapter-package --package-dir /tmp/ng-cyclic-sno-metric-adapter-package
uv run ng-synthetic-report-package --output-dir /tmp/ng-synthetic-report-package
uv run ng-validate-report-package --report-dir /tmp/ng-synthetic-report-package
uv run ng-synthetic-topology-report-package --output-dir /tmp/ng-synthetic-topology-report-package
uv run ng-validate-topology-report-package --report-dir /tmp/ng-synthetic-topology-report-package
uv run ng-synthetic-sensitivity-report-package --output-dir /tmp/ng-synthetic-sensitivity-report-package
uv run ng-validate-sensitivity-report-package --report-dir /tmp/ng-synthetic-sensitivity-report-package
uv run ng-smoke-gpt2 --model-key gpt2 --prompt-set weekdays_v0 --structure-report
uv run ng-smoke-gpt2 --model-key gpt2 --prompt-set weekdays_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key distilgpt2 --prompt-set weekdays_v0 --structure-report
uv run ng-smoke-gpt2 --model-key distilgpt2 --prompt-set weekdays_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key gpt2 --prompt-set months_v0 --structure-report
uv run ng-smoke-gpt2 --model-key gpt2 --prompt-set months_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key distilgpt2 --prompt-set months_v0 --structure-report
uv run ng-smoke-gpt2 --model-key distilgpt2 --prompt-set months_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key gpt2 --prompt-set letters_v0 --structure-report
uv run ng-smoke-gpt2 --model-key gpt2 --prompt-set letters_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key distilgpt2 --prompt-set letters_v0 --structure-report
uv run ng-smoke-gpt2 --model-key distilgpt2 --prompt-set letters_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key gpt2 --prompt-set letters_multitemplate_v0 --structure-report
uv run ng-smoke-gpt2 --model-key gpt2 --prompt-set letters_multitemplate_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key distilgpt2 --prompt-set letters_multitemplate_v0 --structure-report
uv run ng-smoke-gpt2 --model-key distilgpt2 --prompt-set letters_multitemplate_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia70m --prompt-set weekdays_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia70m --prompt-set weekdays_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia70m --prompt-set months_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia70m --prompt-set months_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia70m --prompt-set letters_multitemplate_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia70m --prompt-set letters_multitemplate_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia160m --prompt-set weekdays_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia160m --prompt-set weekdays_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia160m --prompt-set months_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia160m --prompt-set months_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia160m --prompt-set letters_multitemplate_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia160m --prompt-set letters_multitemplate_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia410m --prompt-set weekdays_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia410m --prompt-set weekdays_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia410m --prompt-set months_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia410m --prompt-set months_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia410m --prompt-set letters_multitemplate_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia410m --prompt-set letters_multitemplate_shuffled_labels_v0 --structure-report
uv run ng-validate-prompt-set --all
uv run ng-validate-prompt-set --prompt-set weekdays_identity_control_v0 --prompt-set weekdays_line_order_control_v0 --prompt-set months_identity_control_v0 --prompt-set months_line_order_control_v0
uv run ng-validate-prompt-set --prompt-set mod10_addition_v0 --prompt-set mod10_addition_shuffled_labels_v0
uv run ng-validate-prompt-set --prompt-set months_offset_addition_v0 --prompt-set months_offset_addition_shuffled_labels_v0
uv run ng-validate-prompt-set --prompt-set months_offset_addition_multitemplate_v0 --prompt-set months_offset_addition_multitemplate_shuffled_labels_v0
uv run ng-validate-prompt-set --prompt-set months_offset_addition_multitemplate_answered_v0 --prompt-set months_offset_addition_multitemplate_answered_shuffled_labels_v0
uv run ng-validate-prompt-set --prompt-set months_offset_addition_multitemplate_choices_v0 --prompt-set months_offset_addition_multitemplate_choices_shuffled_labels_v0
uv run ng-prompt-set-behavior --model-key pythia410m --prompt-set months_offset_addition_multitemplate_choices_v0 --output /tmp/ng-prompt-set-behavior/months_offset_addition_multitemplate_choices_pythia410m.json
uv run ng-validate-smoke-suite-spec --suite-spec protocols/smoke_suites/letters_multitemplate_v0.json
uv run ng-validate-smoke-suite-spec --suite-spec protocols/smoke_suites/letters_multitemplate_pythia70m_v0.json
uv run ng-validate-smoke-suite-spec --suite-spec protocols/smoke_suites/letters_multitemplate_pythia160m_v0.json
uv run ng-validate-smoke-suite-spec --suite-spec protocols/smoke_suites/letters_multitemplate_pythia410m_v0.json
uv run ng-validate-smoke-suite-spec --suite-spec protocols/smoke_suites/months_offset_addition_multitemplate_v0.json
uv run ng-validate-smoke-suite-spec --suite-spec protocols/smoke_suites/months_offset_addition_multitemplate_answered_v0.json
uv run ng-validate-smoke-suite-spec --suite-spec protocols/smoke_suites/months_offset_addition_multitemplate_pythia70m_v0.json
uv run ng-validate-smoke-suite-spec --suite-spec protocols/smoke_suites/months_offset_addition_multitemplate_pythia160m_v0.json
uv run ng-validate-smoke-suite-spec --suite-spec protocols/smoke_suites/months_offset_addition_multitemplate_pythia410m_v0.json
uv run ng-validate-smoke-suite-spec --suite-spec protocols/smoke_suites/months_offset_addition_multitemplate_answered_pythia70m_v0.json
uv run ng-validate-smoke-suite-spec --suite-spec protocols/smoke_suites/months_offset_addition_multitemplate_answered_pythia160m_v0.json
uv run ng-validate-smoke-suite-spec --suite-spec protocols/smoke_suites/months_offset_addition_multitemplate_answered_pythia410m_v0.json
uv run ng-build-smoke-suite-spec --repo-root . --model-key pythia1b --output /tmp/letters_multitemplate_pythia1b_v0.json
uv run ng-validate-smoke-suite-spec --suite-spec /tmp/letters_multitemplate_pythia1b_v0.json
uv run ng-smoke-suite-summary --suite-spec protocols/smoke_suites/letters_multitemplate_v0.json --run-root "$NG_RUN_ROOT" \
  --output "$NG_REPORT_ROOT/generated/letters_multitemplate_v0_suite_summary.json"
uv run ng-smoke-suite-summary --suite-spec protocols/smoke_suites/letters_multitemplate_pythia70m_v0.json --run-root "$NG_RUN_ROOT" \
  --output "$NG_REPORT_ROOT/generated/letters_multitemplate_pythia70m_v0_suite_summary.json"
uv run ng-smoke-suite-summary --suite-spec protocols/smoke_suites/letters_multitemplate_pythia160m_v0.json --run-root "$NG_RUN_ROOT" \
  --output "$NG_REPORT_ROOT/generated/letters_multitemplate_pythia160m_v0_suite_summary.json"
uv run ng-smoke-suite-summary --suite-spec protocols/smoke_suites/letters_multitemplate_pythia410m_v0.json --run-root "$NG_RUN_ROOT" \
  --output "$NG_REPORT_ROOT/generated/letters_multitemplate_pythia410m_v0_suite_summary.json"
uv run ng-smoke-suite-report-package --suite-summary "$NG_REPORT_ROOT/generated/letters_multitemplate_v0_suite_summary.json" \
  --output-dir /tmp/ng-smoke-suite-report-package
uv run ng-smoke-suite-report-package --suite-summary "$NG_REPORT_ROOT/generated/letters_multitemplate_pythia70m_v0_suite_summary.json" \
  --output-dir /tmp/ng-smoke-suite-report-package-pythia70m
uv run ng-smoke-suite-report-package --suite-summary "$NG_REPORT_ROOT/generated/letters_multitemplate_pythia160m_v0_suite_summary.json" \
  --output-dir /tmp/ng-smoke-suite-report-package-pythia160m
uv run ng-smoke-suite-report-package --suite-summary "$NG_REPORT_ROOT/generated/letters_multitemplate_pythia410m_v0_suite_summary.json" \
  --output-dir /tmp/ng-smoke-suite-report-package-pythia410m
uv run ng-validate-smoke-suite-report-package --report-dir /tmp/ng-smoke-suite-report-package
uv run ng-validate-smoke-suite-report-package --report-dir /tmp/ng-smoke-suite-report-package-pythia70m
uv run ng-validate-smoke-suite-report-package --report-dir /tmp/ng-smoke-suite-report-package-pythia160m
uv run ng-validate-smoke-suite-report-package --report-dir /tmp/ng-smoke-suite-report-package-pythia410m
uv run ng-build-benchmark-run-manifest \
  --model-registry protocols/models/small_causal_lms_v0.json \
  --model-key pythia410m \
  --smoke-suite-spec protocols/smoke_suites/letters_multitemplate_pythia410m_v0.json \
  --split-manifest protocols/benchmark_contracts/cyclic_weekday_month_split_manifest_v0.json \
  --gate-report protocols/benchmark_contracts/cyclic_weekday_month_gate_report_v0.json \
  --activation-manifest protocols/benchmark_contracts/cyclic_weekday_month_activation_manifest_v0.json \
  --behavior-manifest protocols/benchmark_contracts/cyclic_weekday_month_behavior_manifest_v0.json \
  --metric-bundle-manifest protocols/benchmark_contracts/cyclic_weekday_month_metric_bundle_manifest_v0.json \
  --output protocols/benchmark_contracts/cyclic_weekday_month_run_manifest_v0.json
uv run ng-build-benchmark-emitted-manifests \
  --run-manifest protocols/benchmark_contracts/cyclic_weekday_month_run_manifest_v0.json \
  --gate-report protocols/benchmark_contracts/cyclic_weekday_month_gate_report_v0.json \
  --output-dir /tmp/ng-benchmark-emitted-manifests \
  --cluster-manifest-hash b7fc567e4f68ef53218483130ce4e4925467518da32cfcdb76c21db8a3d72886 \
  --activation-artifact-uri lab://neural-geometry-lab/artifacts/cyclic_weekday_month_v0/pythia410m/activations/final_token_layers_12_24.safetensors \
  --activation-sha256 29041d06f6340ca6cf75c83918ff80de7fc6cc8a4691a4698b16f8328bebb1d7 \
  --behavior-artifact-uri lab://neural-geometry-lab/artifacts/cyclic_weekday_month_v0/pythia410m/behavior/final_token_layers_12_24.jsonl \
  --behavior-sha256 2dc59cf8382eae969256255a18e37daceab165f5f4bbd968f223ae86717b229e \
  --metric-bundle-artifact-uri lab://neural-geometry-lab/artifacts/cyclic_weekday_month_v0/pythia410m/metrics/metric_bundle.json \
  --metric-bundle-sha256 c62e9e740fa39316e027a42f42983725467f338cc1b8b8d441f760d8485a7d2f
uv run ng-validate-benchmark-contract \
  protocols/benchmark_contracts/cyclic_weekday_month_split_manifest_v0.json \
  protocols/benchmark_contracts/cyclic_weekday_month_gate_report_v0.json \
  protocols/benchmark_contracts/cyclic_weekday_month_run_manifest_v0.json \
  protocols/benchmark_contracts/cyclic_weekday_month_activation_manifest_v0.json \
  protocols/benchmark_contracts/cyclic_weekday_month_behavior_manifest_v0.json \
  protocols/benchmark_contracts/cyclic_weekday_month_metric_bundle_manifest_v0.json \
  protocols/benchmark_contracts/cyclic_weekday_month_benchmark_report_package_v0.json
uv run ng-validate-benchmark-report-package \
  protocols/benchmark_contracts/cyclic_weekday_month_benchmark_report_package_v0.json
uv run ng-plan-cyclic-benchmark \
  --run-manifest protocols/benchmark_contracts/cyclic_weekday_month_run_manifest_v0.json \
  --split-manifest protocols/benchmark_contracts/cyclic_weekday_month_split_manifest_v0.json \
  --gate-report protocols/benchmark_contracts/cyclic_weekday_month_gate_report_v0.json \
  --report-package protocols/benchmark_contracts/cyclic_weekday_month_benchmark_report_package_v0.json \
  --output-dir /tmp/ng-cyclic-benchmark-plan
uv run pytest tests/test_cyclic_benchmark_runner.py -q
uv run ng-diagnose-cyclic-families \
  --execution-plan /tmp/ng-cyclic-benchmark-payload/cyclic_benchmark_execution_plan.json \
  --metric-bundle /tmp/ng-cyclic-benchmark-payload/metrics/metric_bundle.json \
  --output /tmp/ng-cyclic-family-diagnostics/cyclic_family_diagnostics.json
uv run ng-diagnose-cyclic-behavior \
  --execution-plan /tmp/ng-cyclic-benchmark-payload/cyclic_benchmark_execution_plan.json \
  --behavior /tmp/ng-cyclic-benchmark-payload/behavior/final_token_layers_12_24.jsonl \
  --output /tmp/ng-cyclic-behavior-diagnostics/cyclic_behavior_diagnostics.json
uv run ng-diagnose-cyclic-identity-residual \
  --execution-plan /tmp/ng-cyclic-benchmark-payload/cyclic_benchmark_execution_plan.json \
  --metric-bundle /tmp/ng-cyclic-benchmark-payload/metrics/metric_bundle.json \
  --activations /tmp/ng-cyclic-benchmark-payload/activations/final_token_layers_12_24.safetensors \
  --output /tmp/ng-cyclic-identity-residual-diagnostics/cyclic_identity_residual_diagnostics.json
uv run ng-diagnose-cyclic-abstractions \
  --execution-plan /tmp/ng-cyclic-benchmark-payload/cyclic_benchmark_execution_plan.json \
  --metric-bundle /tmp/ng-cyclic-benchmark-payload/metrics/metric_bundle.json \
  --output /tmp/ng-cyclic-abstraction-diagnostics/cyclic_abstraction_competition_diagnostics.json
uv run pytest tests/test_cyclic_abstraction_decomposition.py -q
uv run ng-diagnose-cyclic-abstraction-decomposition \
  --execution-plan /tmp/ng-cyclic-benchmark-payload/cyclic_benchmark_execution_plan.json \
  --metric-bundle /tmp/ng-cyclic-benchmark-payload/metrics/metric_bundle.json \
  --output /tmp/ng-cyclic-abstraction-decomposition-diagnostics/cyclic_abstraction_decomposition_diagnostics.json
uv run pytest tests/test_cyclic_tomography_atlas.py -q
uv run ng-cyclic-tomography-atlas \
  --decomposition-report /tmp/ng-cyclic-abstraction-decomposition-diagnostics/cyclic_abstraction_decomposition_diagnostics.json \
  --output /tmp/ng-cyclic-tomography-atlas/tomography_atlas.json
uv run ng-cyclic-tomography-atlas-package \
  --decomposition-report /tmp/ng-cyclic-abstraction-decomposition-diagnostics/cyclic_abstraction_decomposition_diagnostics.json \
  --output-dir /tmp/ng-cyclic-tomography-atlas-package
uv run ng-validate-cyclic-tomography-atlas-package \
  --report-dir /tmp/ng-cyclic-tomography-atlas-package
uv run pytest tests/test_cyclic_tomology_layer_profile.py -q
uv run ng-cyclic-tomology-layer-profile \
  --atlas /tmp/ng-cyclic-tomography-atlas/tomography_atlas.json \
  --output /tmp/ng-cyclic-tomology-layer-profile/tomology_layer_profile.json
uv run ng-cyclic-tomology-layer-profile-package \
  --atlas /tmp/ng-cyclic-tomography-atlas/tomography_atlas.json \
  --output-dir /tmp/ng-cyclic-tomology-layer-profile-package
uv run ng-validate-cyclic-tomology-layer-profile-package \
  --report-dir /tmp/ng-cyclic-tomology-layer-profile-package
uv run pytest tests/test_cyclic_tomology_pattern_catalog.py -q
uv run ng-cyclic-tomology-pattern-catalog \
  --layer-profile /tmp/ng-cyclic-tomology-layer-profile/tomology_layer_profile.json \
  --output /tmp/ng-cyclic-tomology-pattern-catalog/tomology_pattern_catalog.json
uv run ng-cyclic-tomology-pattern-catalog-package \
  --layer-profile /tmp/ng-cyclic-tomology-layer-profile/tomology_layer_profile.json \
  --output-dir /tmp/ng-cyclic-tomology-pattern-catalog-package
uv run ng-validate-cyclic-tomology-pattern-catalog-package \
  --report-dir /tmp/ng-cyclic-tomology-pattern-catalog-package
uv run pytest tests/test_cyclic_tomology_transition_matrix.py -q
uv run ng-cyclic-tomology-transition-matrix \
  --pattern-catalog /tmp/ng-cyclic-tomology-pattern-catalog/tomology_pattern_catalog.json \
  --output /tmp/ng-cyclic-tomology-transition-matrix/tomology_transition_matrix.json
uv run ng-cyclic-tomology-transition-matrix-package \
  --pattern-catalog /tmp/ng-cyclic-tomology-pattern-catalog/tomology_pattern_catalog.json \
  --output-dir /tmp/ng-cyclic-tomology-transition-matrix-package
uv run ng-validate-cyclic-tomology-transition-matrix-package \
  --report-dir /tmp/ng-cyclic-tomology-transition-matrix-package
uv run pytest tests/test_cyclic_tomology_open_registry.py -q
uv run ng-cyclic-tomology-open-registry \
  --layer-profile /tmp/ng-cyclic-tomology-layer-profile/tomology_layer_profile.json \
  --pattern-catalog /tmp/ng-cyclic-tomology-pattern-catalog/tomology_pattern_catalog.json \
  --transition-matrix /tmp/ng-cyclic-tomology-transition-matrix/tomology_transition_matrix.json \
  --output /tmp/ng-cyclic-tomology-open-registry/open_tomology_registry.json
uv run ng-cyclic-tomology-open-registry-package \
  --layer-profile /tmp/ng-cyclic-tomology-layer-profile/tomology_layer_profile.json \
  --pattern-catalog /tmp/ng-cyclic-tomology-pattern-catalog/tomology_pattern_catalog.json \
  --transition-matrix /tmp/ng-cyclic-tomology-transition-matrix/tomology_transition_matrix.json \
  --output-dir /tmp/ng-cyclic-tomology-open-registry-package
uv run ng-validate-cyclic-tomology-open-registry-package \
  --report-dir /tmp/ng-cyclic-tomology-open-registry-package
uv run pytest tests/test_signature_fidelity_dataset.py -q
uv run ng-build-signature-fidelity-dataset \
  --repo-root . \
  --open-registry /tmp/ng-cyclic-tomology-open-registry/open_tomology_registry.json \
  --output /tmp/ng-signature-fidelity-dataset/signature_fidelity_dataset.json
uv run ng-validate-signature-fidelity-dataset \
  --dataset /tmp/ng-signature-fidelity-dataset/signature_fidelity_dataset.json
uv run pytest tests/test_signature_fidelity_synthetic_dataset.py -q
uv run ng-synthetic-signature-fidelity-dataset \
  --repo-root . \
  --count-per-label 12 \
  --assign-splits \
  --output /tmp/ng-signature-fidelity-synthetic-dataset/synthetic_signature_fidelity_dataset.json
uv run ng-validate-synthetic-signature-fidelity-dataset \
  --dataset /tmp/ng-signature-fidelity-synthetic-dataset/synthetic_signature_fidelity_dataset.json
uv run pytest tests/test_signature_fidelity_split_assignment.py -q
uv run ng-assign-signature-fidelity-splits \
  --repo-root . \
  --dataset /tmp/ng-signature-fidelity-dataset/signature_fidelity_dataset.json \
  --output /tmp/ng-signature-fidelity-dataset/signature_fidelity_dataset_split.json
uv run ng-validate-signature-fidelity-splits \
  --dataset /tmp/ng-signature-fidelity-dataset/signature_fidelity_dataset_split.json
uv run pytest tests/test_signature_fidelity_activation_manifest.py -q
uv run ng-signature-fidelity-activation-manifest \
  --repo-root . \
  --activation-manifest protocols/benchmark_contracts/cyclic_weekday_month_activation_manifest_v0.json \
  --behavior-manifest protocols/benchmark_contracts/cyclic_weekday_month_behavior_manifest_v0.json \
  --metric-bundle-manifest protocols/benchmark_contracts/cyclic_weekday_month_metric_bundle_manifest_v0.json \
  --output /tmp/ng-signature-fidelity-activation-manifest/activation_dataset_manifest.json
uv run ng-validate-signature-fidelity-activation-manifest \
  --manifest /tmp/ng-signature-fidelity-activation-manifest/activation_dataset_manifest.json \
  --activation-manifest protocols/benchmark_contracts/cyclic_weekday_month_activation_manifest_v0.json \
  --behavior-manifest protocols/benchmark_contracts/cyclic_weekday_month_behavior_manifest_v0.json \
  --metric-bundle-manifest protocols/benchmark_contracts/cyclic_weekday_month_metric_bundle_manifest_v0.json
uv run pytest tests/test_signature_fidelity_activation_extractor_contract.py -q
uv run ng-signature-fidelity-activation-extractor-contract \
  --repo-root . \
  --activation-dataset-manifest /tmp/ng-signature-fidelity-activation-manifest/activation_dataset_manifest.json \
  --output /tmp/ng-signature-fidelity-activation-extractor-contract/activation_extractor_contract.json
uv run ng-validate-signature-fidelity-activation-extractor-contract \
  --contract /tmp/ng-signature-fidelity-activation-extractor-contract/activation_extractor_contract.json \
  --activation-dataset-manifest /tmp/ng-signature-fidelity-activation-manifest/activation_dataset_manifest.json
uv run pytest tests/test_signature_fidelity_activation_extraction_report.py -q
uv run ng-signature-fidelity-activation-extraction-report \
  --repo-root . \
  --contract /tmp/ng-signature-fidelity-activation-extractor-contract/activation_extractor_contract.json \
  --activation-dataset-manifest /tmp/ng-signature-fidelity-activation-manifest/activation_dataset_manifest.json \
  --state-tensor-payload "$NG_ACTIVATION_STATE_TENSOR_PAYLOAD" \
  --behavior-payload "$NG_BEHAVIOR_PAYLOAD" \
  --metric-bundle-payload "$NG_METRIC_BUNDLE_PAYLOAD" \
  --output /tmp/ng-signature-fidelity-activation-extraction-report/activation_extraction_report.json
uv run ng-validate-signature-fidelity-activation-extraction-report \
  --report /tmp/ng-signature-fidelity-activation-extraction-report/activation_extraction_report.json \
  --contract /tmp/ng-signature-fidelity-activation-extractor-contract/activation_extractor_contract.json \
  --activation-dataset-manifest /tmp/ng-signature-fidelity-activation-manifest/activation_dataset_manifest.json
uv run ng-signature-fidelity-activation-extraction-report-package \
  --repo-root . \
  --report /tmp/ng-signature-fidelity-activation-extraction-report/activation_extraction_report.json \
  --output-dir /tmp/ng-signature-fidelity-activation-extraction-report-package
uv run ng-validate-signature-fidelity-activation-extraction-report-package \
  --report-dir /tmp/ng-signature-fidelity-activation-extraction-report-package
uv run pytest tests/test_signature_fidelity_activation_rows_contract.py -q
uv run ng-signature-fidelity-activation-rows-contract \
  --repo-root . \
  --activation-extraction-report-package /tmp/ng-signature-fidelity-activation-extraction-report-package \
  --output /tmp/ng-signature-fidelity-activation-rows-contract/activation_rows_contract.json
uv run ng-validate-signature-fidelity-activation-rows-contract \
  --contract /tmp/ng-signature-fidelity-activation-rows-contract/activation_rows_contract.json \
  --activation-extraction-report-package /tmp/ng-signature-fidelity-activation-extraction-report-package
uv run pytest tests/test_signature_fidelity_activation_rows.py -q
uv run ng-build-signature-fidelity-activation-rows \
  --repo-root . \
  --activation-rows-contract /tmp/ng-signature-fidelity-activation-rows-contract/activation_rows_contract.json \
  --activation-extraction-report-package /tmp/ng-signature-fidelity-activation-extraction-report-package \
  --output /tmp/ng-signature-fidelity-activation-rows/activation_rows.json
uv run ng-validate-signature-fidelity-activation-rows \
  --dataset /tmp/ng-signature-fidelity-activation-rows/activation_rows.json \
  --activation-rows-contract /tmp/ng-signature-fidelity-activation-rows-contract/activation_rows_contract.json \
  --activation-extraction-report-package /tmp/ng-signature-fidelity-activation-extraction-report-package
uv run pytest tests/test_signature_fidelity_activation_baseline_observer.py -q
uv run ng-signature-fidelity-activation-baseline-observer \
  --repo-root . \
  --dataset /tmp/ng-signature-fidelity-activation-rows/activation_rows.json \
  --output /tmp/ng-signature-fidelity-activation-baseline-observer/activation_baseline_observer_report.json
uv run ng-validate-signature-fidelity-activation-baseline-observer \
  --report /tmp/ng-signature-fidelity-activation-baseline-observer/activation_baseline_observer_report.json
uv run pytest tests/test_signature_fidelity_baseline_observer.py -q
uv run ng-signature-fidelity-baseline-observer \
  --repo-root . \
  --dataset /tmp/ng-signature-fidelity-dataset/signature_fidelity_dataset_split.json \
  --output /tmp/ng-signature-fidelity-baseline-observer/baseline_observer_report.json
uv run ng-validate-signature-fidelity-baseline-observer \
  --report /tmp/ng-signature-fidelity-baseline-observer/baseline_observer_report.json
uv run ng-signature-fidelity-baseline-observer-package \
  --repo-root . \
  --dataset /tmp/ng-signature-fidelity-dataset/signature_fidelity_dataset_split.json \
  --output-dir /tmp/ng-signature-fidelity-baseline-observer-package
uv run ng-validate-signature-fidelity-baseline-observer-package \
  --report-dir /tmp/ng-signature-fidelity-baseline-observer-package
uv run pytest tests/test_signature_fidelity_activation_comparison.py -q
uv run ng-signature-fidelity-activation-comparison \
  --repo-root . \
  --metadata-baseline-report /tmp/ng-signature-fidelity-baseline-observer/baseline_observer_report.json \
  --activation-baseline-report /tmp/ng-signature-fidelity-activation-baseline-observer/activation_baseline_observer_report.json \
  --output /tmp/ng-signature-fidelity-activation-comparison/activation_comparison_report.json
uv run ng-validate-signature-fidelity-activation-comparison \
  --report /tmp/ng-signature-fidelity-activation-comparison/activation_comparison_report.json
uv run ng-signature-fidelity-activation-comparison-package \
  --repo-root . \
  --metadata-baseline-report /tmp/ng-signature-fidelity-baseline-observer/baseline_observer_report.json \
  --activation-baseline-report /tmp/ng-signature-fidelity-activation-baseline-observer/activation_baseline_observer_report.json \
  --output-dir /tmp/ng-signature-fidelity-activation-comparison-package
uv run ng-validate-signature-fidelity-activation-comparison-package \
  --report-dir /tmp/ng-signature-fidelity-activation-comparison-package
uv run pytest tests/test_signature_fidelity_activation_target_alignment.py -q
uv run ng-signature-fidelity-activation-target-alignment \
  --repo-root . \
  --metadata-dataset /tmp/ng-signature-fidelity-dataset/signature_fidelity_dataset_split.json \
  --activation-rows-dataset /tmp/ng-signature-fidelity-activation-rows/activation_rows.json \
  --output /tmp/ng-signature-fidelity-activation-target-alignment/target_alignment_contract.json
uv run ng-validate-signature-fidelity-activation-target-alignment \
  --contract /tmp/ng-signature-fidelity-activation-target-alignment/target_alignment_contract.json \
  --metadata-dataset /tmp/ng-signature-fidelity-dataset/signature_fidelity_dataset_split.json \
  --activation-rows-dataset /tmp/ng-signature-fidelity-activation-rows/activation_rows.json
uv run pytest tests/test_signature_fidelity_activation_aligned_target_feasibility.py -q
uv run ng-signature-fidelity-activation-aligned-target-feasibility \
  --repo-root . \
  --metadata-dataset /tmp/ng-signature-fidelity-dataset/signature_fidelity_dataset_split.json \
  --activation-rows-dataset /tmp/ng-signature-fidelity-activation-rows/activation_rows.json \
  --target-alignment-contract /tmp/ng-signature-fidelity-activation-target-alignment/target_alignment_contract.json \
  --output /tmp/ng-signature-fidelity-activation-aligned-target-feasibility/aligned_target_feasibility_report.json
uv run ng-validate-signature-fidelity-activation-aligned-target-feasibility \
  --report /tmp/ng-signature-fidelity-activation-aligned-target-feasibility/aligned_target_feasibility_report.json \
  --metadata-dataset /tmp/ng-signature-fidelity-dataset/signature_fidelity_dataset_split.json \
  --activation-rows-dataset /tmp/ng-signature-fidelity-activation-rows/activation_rows.json \
  --target-alignment-contract /tmp/ng-signature-fidelity-activation-target-alignment/target_alignment_contract.json
uv run pytest tests/test_signature_fidelity_activation_aligned_rows_contract.py -q
uv run ng-signature-fidelity-activation-aligned-rows-contract \
  --repo-root . \
  --aligned-target-feasibility-report /tmp/ng-signature-fidelity-activation-aligned-target-feasibility/aligned_target_feasibility_report.json \
  --output /tmp/ng-signature-fidelity-activation-aligned-rows-contract/aligned_rows_contract.json
uv run ng-validate-signature-fidelity-activation-aligned-rows-contract \
  --contract /tmp/ng-signature-fidelity-activation-aligned-rows-contract/aligned_rows_contract.json \
  --aligned-target-feasibility-report /tmp/ng-signature-fidelity-activation-aligned-target-feasibility/aligned_target_feasibility_report.json
uv run pytest tests/test_signature_fidelity_activation_aligned_rows.py -q
uv run ng-build-signature-fidelity-activation-aligned-rows \
  --repo-root . \
  --aligned-rows-contract /tmp/ng-signature-fidelity-activation-aligned-rows-contract/aligned_rows_contract.json \
  --aligned-target-feasibility-report /tmp/ng-signature-fidelity-activation-aligned-target-feasibility/aligned_target_feasibility_report.json \
  --metadata-dataset /tmp/ng-signature-fidelity-dataset/signature_fidelity_dataset_split.json \
  --activation-rows-dataset /tmp/ng-signature-fidelity-activation-rows/activation_rows.json \
  --output /tmp/ng-signature-fidelity-activation-aligned-rows/aligned_rows.json
uv run ng-validate-signature-fidelity-activation-aligned-rows \
  --dataset /tmp/ng-signature-fidelity-activation-aligned-rows/aligned_rows.json \
  --aligned-rows-contract /tmp/ng-signature-fidelity-activation-aligned-rows-contract/aligned_rows_contract.json \
  --aligned-target-feasibility-report /tmp/ng-signature-fidelity-activation-aligned-target-feasibility/aligned_target_feasibility_report.json \
  --metadata-dataset /tmp/ng-signature-fidelity-dataset/signature_fidelity_dataset_split.json \
  --activation-rows-dataset /tmp/ng-signature-fidelity-activation-rows/activation_rows.json
uv run pytest tests/test_signature_fidelity_activation_aligned_baseline_observer.py -q
uv run ng-signature-fidelity-activation-aligned-baseline-observer \
  --repo-root . \
  --dataset /tmp/ng-signature-fidelity-activation-aligned-rows/aligned_rows.json \
  --output /tmp/ng-signature-fidelity-activation-aligned-baseline-observer/aligned_baseline_observer_report.json
uv run ng-validate-signature-fidelity-activation-aligned-baseline-observer \
  --report /tmp/ng-signature-fidelity-activation-aligned-baseline-observer/aligned_baseline_observer_report.json
uv run pytest tests/test_signature_fidelity_activation_aligned_comparison.py -q
uv run ng-signature-fidelity-activation-aligned-comparison \
  --repo-root . \
  --metadata-baseline-report /tmp/ng-signature-fidelity-baseline-observer/baseline_observer_report.json \
  --aligned-activation-baseline-report /tmp/ng-signature-fidelity-activation-aligned-baseline-observer/aligned_baseline_observer_report.json \
  --output /tmp/ng-signature-fidelity-activation-aligned-comparison/aligned_activation_comparison_report.json
uv run ng-validate-signature-fidelity-activation-aligned-comparison \
  --report /tmp/ng-signature-fidelity-activation-aligned-comparison/aligned_activation_comparison_report.json
uv run ng-signature-fidelity-activation-aligned-comparison-package \
  --repo-root . \
  --metadata-baseline-report /tmp/ng-signature-fidelity-baseline-observer/baseline_observer_report.json \
  --aligned-activation-baseline-report /tmp/ng-signature-fidelity-activation-aligned-baseline-observer/aligned_baseline_observer_report.json \
  --output-dir /tmp/ng-signature-fidelity-activation-aligned-comparison-package
uv run ng-validate-signature-fidelity-activation-aligned-comparison-package \
  --report-dir /tmp/ng-signature-fidelity-activation-aligned-comparison-package
uv run pytest tests/test_signature_fidelity_activation_aligned_training_contract.py -q
uv run ng-signature-fidelity-activation-aligned-training-contract \
  --repo-root . \
  --aligned-rows-dataset /tmp/ng-signature-fidelity-activation-aligned-rows/aligned_rows.json \
  --aligned-comparison-report /tmp/ng-signature-fidelity-activation-aligned-comparison/aligned_activation_comparison_report.json \
  --output /tmp/ng-signature-fidelity-activation-aligned-training-contract/aligned_training_contract.json
uv run ng-validate-signature-fidelity-activation-aligned-training-contract \
  --contract /tmp/ng-signature-fidelity-activation-aligned-training-contract/aligned_training_contract.json
uv run pytest tests/test_signature_fidelity_activation_aligned_training_runner.py -q
uv run ng-signature-fidelity-activation-aligned-training-run \
  --repo-root . \
  --aligned-rows-dataset /tmp/ng-signature-fidelity-activation-aligned-rows/aligned_rows.json \
  --aligned-training-contract /tmp/ng-signature-fidelity-activation-aligned-training-contract/aligned_training_contract.json \
  --output /tmp/ng-signature-fidelity-activation-aligned-training-run/aligned_training_run.json
uv run ng-validate-signature-fidelity-activation-aligned-training-run \
  --report /tmp/ng-signature-fidelity-activation-aligned-training-run/aligned_training_run.json
uv run pytest tests/test_signature_fidelity_activation_aligned_training_comparison.py -q
uv run ng-signature-fidelity-activation-aligned-training-comparison \
  --repo-root . \
  --aligned-activation-baseline-report /tmp/ng-signature-fidelity-activation-aligned-baseline-observer/aligned_baseline_observer_report.json \
  --aligned-activation-training-run /tmp/ng-signature-fidelity-activation-aligned-training-run/aligned_training_run.json \
  --output /tmp/ng-signature-fidelity-activation-aligned-training-comparison/aligned_training_comparison_report.json
uv run ng-validate-signature-fidelity-activation-aligned-training-comparison \
  --report /tmp/ng-signature-fidelity-activation-aligned-training-comparison/aligned_training_comparison_report.json
uv run ng-signature-fidelity-activation-aligned-training-comparison-package \
  --repo-root . \
  --aligned-activation-baseline-report /tmp/ng-signature-fidelity-activation-aligned-baseline-observer/aligned_baseline_observer_report.json \
  --aligned-activation-training-run /tmp/ng-signature-fidelity-activation-aligned-training-run/aligned_training_run.json \
  --output-dir /tmp/ng-signature-fidelity-activation-aligned-training-comparison-package
uv run ng-validate-signature-fidelity-activation-aligned-training-comparison-package \
  --report-dir /tmp/ng-signature-fidelity-activation-aligned-training-comparison-package
uv run ng-signature-fidelity-activation-aligned-training-sensitivity \
  --repo-root . \
  --aligned-rows-dataset /tmp/ng-signature-fidelity-activation-aligned-rows/aligned_rows.json \
  --aligned-training-contract /tmp/ng-signature-fidelity-activation-aligned-training-contract/aligned_training_contract.json \
  --aligned-activation-baseline-report /tmp/ng-signature-fidelity-activation-aligned-baseline-observer/aligned_baseline_observer_report.json \
  --output /tmp/ng-signature-fidelity-activation-aligned-training-sensitivity/aligned_training_sensitivity.json \
  --seeds aligned-activation-sensitivity-a,aligned-activation-sensitivity-b \
  --hidden-units 8,16
uv run ng-validate-signature-fidelity-activation-aligned-training-sensitivity \
  --report /tmp/ng-signature-fidelity-activation-aligned-training-sensitivity/aligned_training_sensitivity.json
uv run ng-signature-fidelity-activation-aligned-training-sensitivity-package \
  --repo-root . \
  --aligned-rows-dataset /tmp/ng-signature-fidelity-activation-aligned-rows/aligned_rows.json \
  --aligned-training-contract /tmp/ng-signature-fidelity-activation-aligned-training-contract/aligned_training_contract.json \
  --aligned-activation-baseline-report /tmp/ng-signature-fidelity-activation-aligned-baseline-observer/aligned_baseline_observer_report.json \
  --output-dir /tmp/ng-signature-fidelity-activation-aligned-training-sensitivity-package \
  --seeds aligned-activation-sensitivity-a,aligned-activation-sensitivity-b \
  --hidden-units 8,16
uv run ng-validate-signature-fidelity-activation-aligned-training-sensitivity-package \
  --report-dir /tmp/ng-signature-fidelity-activation-aligned-training-sensitivity-package
uv run pytest tests/test_signature_fidelity_activation_observer_gate.py -q
uv run ng-signature-fidelity-activation-observer-gate \
  --repo-root . \
  --aligned-activation-comparison /tmp/ng-signature-fidelity-activation-aligned-comparison/aligned_activation_comparison_report.json \
  --aligned-training-comparison /tmp/ng-signature-fidelity-activation-aligned-training-comparison/aligned_training_comparison_report.json \
  --aligned-training-sensitivity /tmp/ng-signature-fidelity-activation-aligned-training-sensitivity/aligned_training_sensitivity.json \
  --output /tmp/ng-signature-fidelity-activation-observer-gate/activation_observer_gate.json
uv run ng-validate-signature-fidelity-activation-observer-gate \
  --report /tmp/ng-signature-fidelity-activation-observer-gate/activation_observer_gate.json
uv run ng-signature-fidelity-activation-observer-gate-package \
  --repo-root . \
  --gate-report /tmp/ng-signature-fidelity-activation-observer-gate/activation_observer_gate.json \
  --output-dir /tmp/ng-signature-fidelity-activation-observer-gate-package
uv run ng-validate-signature-fidelity-activation-observer-gate-package \
  --report-dir /tmp/ng-signature-fidelity-activation-observer-gate-package
uv run pytest tests/test_signature_fidelity_activation_observer_family.py -q
uv run ng-plan-model-ladder \
  --repo-root . \
  --output /tmp/ng-model-ladder-plan.json
uv run ng-signature-fidelity-activation-observer-family-scale-up \
  --repo-root . \
  --model-ladder-plan /tmp/ng-model-ladder-plan.json \
  --gate-report pythia410m=/tmp/ng-signature-fidelity-activation-observer-gate/activation_observer_gate.json \
  --output /tmp/ng-signature-fidelity-activation-observer-family-scale-up/family_scale_up.json
uv run ng-validate-signature-fidelity-activation-observer-family-scale-up \
  --report /tmp/ng-signature-fidelity-activation-observer-family-scale-up/family_scale_up.json
uv run ng-signature-fidelity-activation-observer-family-scale-up-package \
  --repo-root . \
  --family-report /tmp/ng-signature-fidelity-activation-observer-family-scale-up/family_scale_up.json \
  --output-dir /tmp/ng-signature-fidelity-activation-observer-family-scale-up-package
uv run ng-validate-signature-fidelity-activation-observer-family-scale-up-package \
  --report-dir /tmp/ng-signature-fidelity-activation-observer-family-scale-up-package
uv run pytest tests/test_signature_fidelity_activation_observer_readout.py -q
uv run ng-signature-fidelity-activation-observer-readout \
  --repo-root . \
  --aligned-activation-comparison /tmp/ng-signature-fidelity-activation-aligned-comparison/aligned_activation_comparison_report.json \
  --aligned-training-comparison /tmp/ng-signature-fidelity-activation-aligned-training-comparison/aligned_training_comparison_report.json \
  --aligned-training-sensitivity /tmp/ng-signature-fidelity-activation-aligned-training-sensitivity/aligned_training_sensitivity.json \
  --activation-observer-gate /tmp/ng-signature-fidelity-activation-observer-gate/activation_observer_gate.json \
  --family-scale-up /tmp/ng-signature-fidelity-activation-observer-family-scale-up/family_scale_up.json \
  --output /tmp/ng-signature-fidelity-activation-observer-readout/activation_observer_readout.json
uv run ng-validate-signature-fidelity-activation-observer-readout \
  --report /tmp/ng-signature-fidelity-activation-observer-readout/activation_observer_readout.json
uv run pytest tests/test_signature_fidelity_mfkan_surrogate.py -q
uv run ng-signature-fidelity-mfkan-surrogate \
  --repo-root . \
  --dataset /tmp/ng-signature-fidelity-dataset/signature_fidelity_dataset_split.json \
  --output /tmp/ng-signature-fidelity-mfkan-surrogate/mfkan_surrogate_report.json \
  --include-point-field
uv run ng-validate-signature-fidelity-mfkan-surrogate \
  --report /tmp/ng-signature-fidelity-mfkan-surrogate/mfkan_surrogate_report.json
uv run pytest tests/test_signature_fidelity_point_field_observer.py -q
uv run ng-signature-fidelity-point-field-observer \
  --repo-root . \
  --dataset /tmp/ng-signature-fidelity-dataset/signature_fidelity_dataset_split.json \
  --output /tmp/ng-signature-fidelity-point-field-observer/point_field_report.json
uv run ng-validate-signature-fidelity-point-field-observer \
  --report /tmp/ng-signature-fidelity-point-field-observer/point_field_report.json
uv run pytest tests/test_signature_fidelity_surrogate_comparison.py -q
uv run ng-signature-fidelity-surrogate-comparison \
  --repo-root . \
  --dataset /tmp/ng-signature-fidelity-dataset/signature_fidelity_dataset_split.json \
  --output /tmp/ng-signature-fidelity-surrogate-comparison/surrogate_comparison_report.json
uv run ng-validate-signature-fidelity-surrogate-comparison \
  --report /tmp/ng-signature-fidelity-surrogate-comparison/surrogate_comparison_report.json
uv run ng-signature-fidelity-surrogate-comparison-package \
  --repo-root . \
  --dataset /tmp/ng-signature-fidelity-dataset/signature_fidelity_dataset_split.json \
  --output-dir /tmp/ng-signature-fidelity-surrogate-comparison-package
uv run ng-validate-signature-fidelity-surrogate-comparison-package \
  --report-dir /tmp/ng-signature-fidelity-surrogate-comparison-package
uv run pytest tests/test_signature_fidelity_mfkan_training_contract.py -q
uv run ng-signature-fidelity-mfkan-training-contract \
  --repo-root . \
  --dataset /tmp/ng-signature-fidelity-dataset/signature_fidelity_dataset_split.json \
  --output /tmp/ng-signature-fidelity-mfkan-training-contract/mfkan_training_contract.json
uv run ng-validate-signature-fidelity-mfkan-training-contract \
  --contract /tmp/ng-signature-fidelity-mfkan-training-contract/mfkan_training_contract.json
uv run pytest tests/test_signature_fidelity_mfkan_training_runner.py -q
uv run ng-signature-fidelity-mfkan-training-run \
  --repo-root . \
  --dataset /tmp/ng-signature-fidelity-dataset/signature_fidelity_dataset_split.json \
  --output /tmp/ng-signature-fidelity-mfkan-training-run/mfkan_training_run.json
uv run ng-validate-signature-fidelity-mfkan-training-run \
  --report /tmp/ng-signature-fidelity-mfkan-training-run/mfkan_training_run.json
uv run pytest tests/test_signature_fidelity_mfkan_training_comparison.py -q
uv run ng-signature-fidelity-mfkan-training-comparison \
  --repo-root . \
  --dataset /tmp/ng-signature-fidelity-dataset/signature_fidelity_dataset_split.json \
  --output /tmp/ng-signature-fidelity-mfkan-training-comparison/mfkan_training_comparison_report.json
uv run ng-validate-signature-fidelity-mfkan-training-comparison \
  --report /tmp/ng-signature-fidelity-mfkan-training-comparison/mfkan_training_comparison_report.json
uv run ng-signature-fidelity-mfkan-training-comparison-package \
  --repo-root . \
  --dataset /tmp/ng-signature-fidelity-dataset/signature_fidelity_dataset_split.json \
  --output-dir /tmp/ng-signature-fidelity-mfkan-training-comparison-package
uv run ng-validate-signature-fidelity-mfkan-training-comparison-package \
  --report-dir /tmp/ng-signature-fidelity-mfkan-training-comparison-package
uv run pytest tests/test_signature_fidelity_synthetic_mfkan_gate.py -q
uv run ng-synthetic-signature-fidelity-mfkan-gate \
  --repo-root . \
  --count-per-label 12 \
  --output /tmp/ng-signature-fidelity-synthetic-mfkan-gate/synthetic_mfkan_gate.json \
  --comparison-package-dir /tmp/ng-signature-fidelity-synthetic-mfkan-gate/comparison_package
uv run ng-validate-synthetic-signature-fidelity-mfkan-gate \
  --report /tmp/ng-signature-fidelity-synthetic-mfkan-gate/synthetic_mfkan_gate.json
uv run ng-synthetic-signature-fidelity-mfkan-sensitivity \
  --repo-root . \
  --counts 8,12 \
  --seeds synthetic_signature_fidelity_mfkan_sensitivity_a,synthetic_signature_fidelity_mfkan_sensitivity_b \
  --output /tmp/ng-signature-fidelity-synthetic-mfkan-sensitivity/synthetic_mfkan_sensitivity.json
uv run ng-validate-synthetic-signature-fidelity-mfkan-sensitivity \
  --report /tmp/ng-signature-fidelity-synthetic-mfkan-sensitivity/synthetic_mfkan_sensitivity.json
uv run pytest tests/test_signature_fidelity_mfkan_replay.py -q
uv run ng-signature-fidelity-mfkan-replay \
  --repo-root . \
  --dataset /tmp/ng-signature-fidelity-dataset/signature_fidelity_dataset_split.json \
  --output /tmp/ng-signature-fidelity-mfkan-replay/mfkan_replay.json \
  --comparison-package-dir /tmp/ng-signature-fidelity-mfkan-replay/comparison_package
uv run ng-validate-signature-fidelity-mfkan-replay \
  --report /tmp/ng-signature-fidelity-mfkan-replay/mfkan_replay.json
uv run ng-signature-fidelity-mfkan-replay-sensitivity \
  --repo-root . \
  --dataset /tmp/ng-signature-fidelity-dataset/signature_fidelity_dataset_split.json \
  --seeds signature_fidelity_real_metadata_mfkan_replay_a,signature_fidelity_real_metadata_mfkan_replay_b \
  --hidden-units 8,16 \
  --output /tmp/ng-signature-fidelity-mfkan-replay-sensitivity/mfkan_replay_sensitivity.json
uv run ng-validate-signature-fidelity-mfkan-replay-sensitivity \
  --report /tmp/ng-signature-fidelity-mfkan-replay-sensitivity/mfkan_replay_sensitivity.json
uv run ng-signature-fidelity-mfkan-replay-sensitivity-package \
  --repo-root . \
  --sensitivity-report /tmp/ng-signature-fidelity-mfkan-replay-sensitivity/mfkan_replay_sensitivity.json \
  --output-dir /tmp/ng-signature-fidelity-mfkan-replay-sensitivity-package
uv run ng-validate-signature-fidelity-mfkan-replay-sensitivity-package \
  --report-dir /tmp/ng-signature-fidelity-mfkan-replay-sensitivity-package
uv run pytest tests/test_signature_fidelity_mfkan_readout.py -q
uv run ng-signature-fidelity-mfkan-readout \
  --repo-root . \
  --training-comparison /tmp/ng-signature-fidelity-mfkan-training-comparison/mfkan_training_comparison_report.json \
  --replay-summary /tmp/ng-signature-fidelity-mfkan-replay/mfkan_replay.json \
  --replay-sensitivity /tmp/ng-signature-fidelity-mfkan-replay-sensitivity/mfkan_replay_sensitivity.json \
  --output /tmp/ng-signature-fidelity-mfkan-readout/mfkan_readout.json
uv run ng-validate-signature-fidelity-mfkan-readout \
  --report /tmp/ng-signature-fidelity-mfkan-readout/mfkan_readout.json
uv run ng-plan-model-ladder \
  --repo-root . \
  --output /tmp/ng-model-ladder-plan.json
uv run ng-plan-model-execution \
  --repo-root . \
  --model-key pythia1b \
  --output /tmp/ng-model-execution-plan-pythia1b.json
uv run pytest tests/test_tomographic_scan.py -q
uv run ng-tomographic-scan-plan \
  --repo-root . \
  --output /tmp/ng-tomographic-scan-plan/pythia_family_baseline_tomographic_scan_v0.json
uv run ng-validate-tomographic-scan-plan \
  --plan /tmp/ng-tomographic-scan-plan/pythia_family_baseline_tomographic_scan_v0.json
uv run ng-tomographic-scan-plan \
  --repo-root . \
  --model-keys pythia410m,pythia2_8b,pythia12b \
  --prompt-sets weekdays_v0,months_v0,letters_multitemplate_v0,months_offset_addition_multitemplate_answered_v0,months_offset_addition_multitemplate_v0,months_offset_addition_multitemplate_choices_v0 \
  --scan-id pythia_family_z2_regional_tomology_v0 \
  --resolution-level Z2_REGIONAL_TOMOLOGY \
  --layer-policy regional_dense_layer_indices \
  --output /tmp/ng-tomographic-scan-plan/pythia_family_z2_regional_tomology_v0.json
uv run ng-validate-tomographic-scan-plan \
  --plan /tmp/ng-tomographic-scan-plan/pythia_family_z2_regional_tomology_v0.json
uv run ng-tomographic-scan-readout \
  --repo-root . \
  --plan /tmp/ng-tomographic-scan-plan/pythia_family_baseline_tomographic_scan_v0.json \
  --scan-root /tmp/ng-answer-visible-pythia-runs \
  --output /tmp/ng-tomographic-scan-readout/pythia_family_baseline_tomographic_readout_v0.json
uv run pytest tests/test_tomographic_zoom_targets.py -q
uv run ng-tomographic-zoom-targets \
  --repo-root . \
  --readout /tmp/ng-tomographic-scan-readout/pythia_family_baseline_tomographic_readout_v0.json \
  --output /tmp/ng-tomographic-zoom-targets/pythia_family_baseline_zoom_targets_v0.json
uv run ng-validate-tomographic-zoom-targets \
  --targets /tmp/ng-tomographic-zoom-targets/pythia_family_baseline_zoom_targets_v0.json
uv run pytest tests/test_tomographic_surrogate.py -q
uv run ng-build-tomographic-surrogate-dataset \
  --repo-root . \
  --readout /tmp/ng-tomographic-scan-readout/pythia_family_baseline_tomographic_readout_v0.json \
  --readout /tmp/ng-tomographic-scan-readout/pythia_family_z2_regional_tomology_readout_v0.json \
  --zoom-targets /tmp/ng-tomographic-zoom-targets/pythia_family_baseline_zoom_targets_v0.json \
  --output /tmp/ng-tomographic-surrogate-dataset/pythia_tomographic_surrogate_rows_v0.json
uv run ng-validate-tomographic-surrogate-dataset \
  --dataset /tmp/ng-tomographic-surrogate-dataset/pythia_tomographic_surrogate_rows_v0.json
uv run ng-tomographic-surrogate-baseline \
  --repo-root . \
  --dataset /tmp/ng-tomographic-surrogate-dataset/pythia_tomographic_surrogate_rows_v0.json \
  --output /tmp/ng-tomographic-surrogate-baseline/pythia_tomographic_surrogate_baseline_v0.json
uv run ng-validate-tomographic-surrogate-baseline \
  --report /tmp/ng-tomographic-surrogate-baseline/pythia_tomographic_surrogate_baseline_v0.json
uv run pytest tests/test_tomographic_mfkan_training_contract.py -q
uv run ng-tomographic-mfkan-training-contract \
  --repo-root . \
  --dataset /tmp/ng-tomographic-surrogate-dataset/pythia_tomographic_surrogate_rows_v0.json \
  --baseline-report /tmp/ng-tomographic-surrogate-baseline/pythia_tomographic_surrogate_baseline_v0.json \
  --output /tmp/ng-tomographic-mfkan-training-contract/pythia_tomographic_mfkan_training_contract_v0.json
uv run ng-validate-tomographic-mfkan-training-contract \
  --contract /tmp/ng-tomographic-mfkan-training-contract/pythia_tomographic_mfkan_training_contract_v0.json
uv run pytest tests/test_bspline_mfkan.py -q
uv run pytest tests/test_basis_credit.py -q
uv run pytest tests/test_tomographic_mlp_baseline.py -q
uv run pytest tests/test_tomographic_mfkan_training_runner.py -q
uv run ng-tomographic-mfkan-training-run \
  --repo-root . \
  --dataset /tmp/ng-tomographic-surrogate-dataset/pythia_tomographic_surrogate_rows_v0.json \
  --contract /tmp/ng-tomographic-mfkan-training-contract/pythia_tomographic_mfkan_training_contract_v0.json \
  --output /tmp/ng-tomographic-mfkan-training-run/pythia_tomographic_mfkan_training_run_v0.json \
  --hidden-units 16 \
  --epochs 80
uv run ng-validate-tomographic-mfkan-training-run \
  --report /tmp/ng-tomographic-mfkan-training-run/pythia_tomographic_mfkan_training_run_v0.json
uv run pytest tests/test_tomographic_mfkan_comparison.py -q
uv run ng-tomographic-mfkan-comparison \
  --repo-root . \
  --baseline-report /tmp/ng-tomographic-surrogate-baseline/pythia_tomographic_surrogate_baseline_v0.json \
  --mfkan-run /tmp/ng-tomographic-mfkan-training-run/pythia_tomographic_mfkan_training_run_v0.json \
  --output /tmp/ng-tomographic-mfkan-comparison/pythia_tomographic_mfkan_comparison_v0.json
uv run ng-validate-tomographic-mfkan-comparison \
  --report /tmp/ng-tomographic-mfkan-comparison/pythia_tomographic_mfkan_comparison_v0.json
uv run pytest tests/test_tomographic_mfkan_ablation.py -q
uv run ng-tomographic-mfkan-ablation \
  --repo-root . \
  --dataset /tmp/ng-tomographic-surrogate-dataset/pythia_tomographic_surrogate_rows_v0.json \
  --contract /tmp/ng-tomographic-mfkan-training-contract/pythia_tomographic_mfkan_training_contract_v0.json \
  --output /tmp/ng-tomographic-mfkan-ablation/pythia_tomographic_mfkan_ablation_v0.json \
  --hidden-units 16 \
  --epochs 60
uv run ng-validate-tomographic-mfkan-ablation \
  --report /tmp/ng-tomographic-mfkan-ablation/pythia_tomographic_mfkan_ablation_v0.json
uv run pytest tests/test_tomographic_mfkan_runner_package.py -q
uv run ng-tomographic-mfkan-runner-package \
  --repo-root . \
  --dataset /tmp/ng-tomographic-surrogate-dataset/pythia_tomographic_surrogate_rows_v0.json \
  --baseline-report /tmp/ng-tomographic-surrogate-baseline/pythia_tomographic_surrogate_baseline_v0.json \
  --contract /tmp/ng-tomographic-mfkan-training-contract/pythia_tomographic_mfkan_training_contract_v0.json \
  --training-run /tmp/ng-tomographic-mfkan-training-run/pythia_tomographic_mfkan_training_run_v0.json \
  --comparison /tmp/ng-tomographic-mfkan-comparison/pythia_tomographic_mfkan_comparison_v0.json \
  --ablation /tmp/ng-tomographic-mfkan-ablation/pythia_tomographic_mfkan_ablation_v0.json \
  --output-dir /tmp/ng-tomographic-mfkan-runner-package
uv run ng-validate-tomographic-mfkan-runner-package \
  --report-dir /tmp/ng-tomographic-mfkan-runner-package
uv run pytest tests/test_tomographic_feature_dataset.py -q
uv run ng-build-tomographic-feature-dataset \
  --repo-root . \
  --scan-root /tmp/ng-pythia-family-tomographic-runs \
  --scan-root /tmp/ng-pythia-family-z2-regional-runs \
  --zoom-targets /tmp/ng-tomographic-zoom-targets/pythia_family_baseline_zoom_targets_v0.json \
  --output /tmp/ng-tomographic-feature-dataset/pythia_tomographic_feature_rows_v0.json
uv run ng-validate-tomographic-feature-dataset \
  --dataset /tmp/ng-tomographic-feature-dataset/pythia_tomographic_feature_rows_v0.json
uv run ng-build-tomographic-feature-dataset \
  --repo-root . \
  --scan-root /tmp/ng-pythia-family-tomographic-runs \
  --scan-root /tmp/ng-pythia-family-z2-regional-runs \
  --scan-root /tmp/ng-tinyllama-z1-tomographic-runs \
  --zoom-targets /tmp/ng-tomographic-zoom-targets/pythia_family_baseline_zoom_targets_v0.json \
  --zoom-targets /tmp/ng-tomographic-zoom-targets/tinyllama_z1_zoom_targets_v0.json \
  --output /tmp/ng-tomographic-feature-dataset/cross_arch_pythia_tinyllama_feature_rows_v0.json
uv run ng-validate-tomographic-feature-dataset \
  --dataset /tmp/ng-tomographic-feature-dataset/cross_arch_pythia_tinyllama_feature_rows_v0.json
uv run pytest tests/test_tomographic_feature_split_contract.py -q
uv run ng-build-tomographic-feature-split-contract \
  --repo-root . \
  --dataset /tmp/ng-tomographic-feature-dataset/cross_arch_pythia_tinyllama_feature_rows_v0.json \
  --output /tmp/ng-tomographic-feature-split-contract/cross_arch_pythia_tinyllama_split_contract_v0.json
uv run ng-validate-tomographic-feature-split-contract \
  --contract /tmp/ng-tomographic-feature-split-contract/cross_arch_pythia_tinyllama_split_contract_v0.json
uv run pytest tests/test_tomographic_feature_baseline_observer.py -q
uv run ng-tomographic-feature-baseline-observer \
  --repo-root . \
  --dataset /tmp/ng-tomographic-feature-dataset/cross_arch_pythia_tinyllama_feature_rows_v0.json \
  --split-contract /tmp/ng-tomographic-feature-split-contract/cross_arch_pythia_tinyllama_split_contract_v0.json \
  --output /tmp/ng-tomographic-feature-baseline-observer/cross_arch_pythia_tinyllama_baseline_observer_v0.json
uv run ng-validate-tomographic-feature-baseline-observer \
  --report /tmp/ng-tomographic-feature-baseline-observer/cross_arch_pythia_tinyllama_baseline_observer_v0.json
uv run pytest tests/test_tomographic_feature_mfkan_observer.py -q
uv run ng-tomographic-feature-mfkan-observer \
  --repo-root . \
  --dataset /tmp/ng-tomographic-feature-dataset/cross_arch_pythia_tinyllama_feature_rows_v0.json \
  --split-contract /tmp/ng-tomographic-feature-split-contract/cross_arch_pythia_tinyllama_split_contract_v0.json \
  --baseline-report /tmp/ng-tomographic-feature-baseline-observer/cross_arch_pythia_tinyllama_baseline_observer_v0.json \
  --output /tmp/ng-tomographic-feature-mfkan-observer/cross_arch_pythia_tinyllama_mfkan_observer_v0.json \
  --hidden-units 24 \
  --epochs 120
uv run ng-validate-tomographic-feature-mfkan-observer \
  --report /tmp/ng-tomographic-feature-mfkan-observer/cross_arch_pythia_tinyllama_mfkan_observer_v0.json
uv run pytest tests/test_horizon_oster_program_claim_boundaries.py -q
uv run pytest tests/test_oster_object_model_contract.py -q
uv run ng-oster-object-model-contract --output /tmp/ng-oster-object-model-contract/oster_object_model_contract_v0.json
uv run ng-validate-oster-object-model-contract --contract /tmp/ng-oster-object-model-contract/oster_object_model_contract_v0.json
uv run pytest tests/test_oster_synthetic_partial_geography_benchmark.py -q
uv run ng-oster-synthetic-partial-geography-benchmark --output /tmp/ng-oster-synthetic-partial-geography-benchmark/cycle_with_two_branches_v0.json
uv run ng-validate-oster-synthetic-partial-geography-benchmark --report /tmp/ng-oster-synthetic-partial-geography-benchmark/cycle_with_two_branches_v0.json
uv run pytest tests/test_oster_synthetic_reconstruction_ladder.py -q
uv run ng-oster-synthetic-reconstruction-ladder --output /tmp/ng-oster-synthetic-reconstruction-ladder/reconstruction_ladder_v0.json
uv run ng-validate-oster-synthetic-reconstruction-ladder --report /tmp/ng-oster-synthetic-reconstruction-ladder/reconstruction_ladder_v0.json
uv run pytest tests/test_oster_active_tomography.py -q
uv run ng-oster-active-tomography-benchmark --output /tmp/ng-oster-active-tomography/active_tomography_v0.json
uv run ng-validate-oster-active-tomography-benchmark --report /tmp/ng-oster-active-tomography/active_tomography_v0.json
uv run pytest tests/test_llama_tomographic_ladder.py -q
uv run ng-plan-llama-tomographic-ladder \
  --repo-root . \
  --output /tmp/ng-llama-tomographic-ladder/llama_tomographic_ladder_plan_v0.json
uv run ng-validate-llama-tomographic-ladder \
  --plan /tmp/ng-llama-tomographic-ladder/llama_tomographic_ladder_plan_v0.json
uv run ng-llama-l0-registry-preflight \
  --repo-root . \
  --output /tmp/ng-llama-l0-registry-preflight/llama_l0_registry_preflight_v0.json
uv run ng-validate-llama-l0-registry-preflight \
  --preflight /tmp/ng-llama-l0-registry-preflight/llama_l0_registry_preflight_v0.json
uv run ng-plan-model-ladder \
  --repo-root . \
  --output /tmp/ng-model-ladder-after-tinyllama.json
NG_RUN_ROOT=/tmp/ng-tinyllama-l1-runs uv run ng-smoke-gpt2 \
  --model-key tinyllama_1_1b_chat_v1 \
  --prompt-set weekdays_v0 \
  --structure-report
NG_RUN_ROOT=/tmp/ng-tinyllama-l1-runs uv run ng-smoke-gpt2 \
  --model-key tinyllama_1_1b_chat_v1 \
  --prompt-set weekdays_shuffled_labels_v0 \
  --structure-report
NG_RUN_ROOT=/tmp/ng-tinyllama-l1-runs uv run ng-smoke-gpt2 \
  --model-key tinyllama_1_1b_chat_v1 \
  --prompt-set months_v0 \
  --structure-report
NG_RUN_ROOT=/tmp/ng-tinyllama-l1-runs uv run ng-smoke-gpt2 \
  --model-key tinyllama_1_1b_chat_v1 \
  --prompt-set months_shuffled_labels_v0 \
  --structure-report
NG_RUN_ROOT=/tmp/ng-tinyllama-l1-runs uv run ng-smoke-gpt2 \
  --model-key tinyllama_1_1b_chat_v1 \
  --prompt-set letters_multitemplate_v0 \
  --structure-report
NG_RUN_ROOT=/tmp/ng-tinyllama-l1-runs uv run ng-smoke-gpt2 \
  --model-key tinyllama_1_1b_chat_v1 \
  --prompt-set letters_multitemplate_shuffled_labels_v0 \
  --structure-report
uv run ng-tomographic-scan-plan \
  --repo-root . \
  --model-key tinyllama_1_1b_chat_v1 \
  --scan-id tinyllama_z1_tomographic_scan_v0 \
  --resolution-level Z1_COARSE_MORPHOLOGY \
  --output /tmp/ng-tomographic-scan-plan/tinyllama_z1_tomographic_scan_v0.json
uv run ng-validate-tomographic-scan-plan \
  --plan /tmp/ng-tomographic-scan-plan/tinyllama_z1_tomographic_scan_v0.json
NG_RUN_ROOT=/tmp/ng-tinyllama-z1-tomographic-runs NG_REPORT_ROOT=/tmp/ng-tinyllama-z1-tomographic-reports WANDB_MODE=offline uv run ng-smoke-gpt2 \
  --model-key tinyllama_1_1b_chat_v1 \
  --prompt-set weekdays_v0 \
  --structure-report
NG_RUN_ROOT=/tmp/ng-tinyllama-z1-tomographic-runs NG_REPORT_ROOT=/tmp/ng-tinyllama-z1-tomographic-reports WANDB_MODE=offline uv run ng-smoke-gpt2 \
  --model-key tinyllama_1_1b_chat_v1 \
  --prompt-set weekdays_shuffled_labels_v0 \
  --structure-report
NG_RUN_ROOT=/tmp/ng-tinyllama-z1-tomographic-runs NG_REPORT_ROOT=/tmp/ng-tinyllama-z1-tomographic-reports WANDB_MODE=offline uv run ng-smoke-gpt2 \
  --model-key tinyllama_1_1b_chat_v1 \
  --prompt-set months_v0 \
  --structure-report
NG_RUN_ROOT=/tmp/ng-tinyllama-z1-tomographic-runs NG_REPORT_ROOT=/tmp/ng-tinyllama-z1-tomographic-reports WANDB_MODE=offline uv run ng-smoke-gpt2 \
  --model-key tinyllama_1_1b_chat_v1 \
  --prompt-set months_shuffled_labels_v0 \
  --structure-report
NG_RUN_ROOT=/tmp/ng-tinyllama-z1-tomographic-runs NG_REPORT_ROOT=/tmp/ng-tinyllama-z1-tomographic-reports WANDB_MODE=offline uv run ng-smoke-gpt2 \
  --model-key tinyllama_1_1b_chat_v1 \
  --prompt-set letters_multitemplate_v0 \
  --structure-report
NG_RUN_ROOT=/tmp/ng-tinyllama-z1-tomographic-runs NG_REPORT_ROOT=/tmp/ng-tinyllama-z1-tomographic-reports WANDB_MODE=offline uv run ng-smoke-gpt2 \
  --model-key tinyllama_1_1b_chat_v1 \
  --prompt-set letters_multitemplate_shuffled_labels_v0 \
  --structure-report
NG_RUN_ROOT=/tmp/ng-tinyllama-z1-tomographic-runs NG_REPORT_ROOT=/tmp/ng-tinyllama-z1-tomographic-reports WANDB_MODE=offline uv run ng-smoke-gpt2 \
  --model-key tinyllama_1_1b_chat_v1 \
  --prompt-set months_offset_addition_multitemplate_v0 \
  --structure-report
NG_RUN_ROOT=/tmp/ng-tinyllama-z1-tomographic-runs NG_REPORT_ROOT=/tmp/ng-tinyllama-z1-tomographic-reports WANDB_MODE=offline uv run ng-smoke-gpt2 \
  --model-key tinyllama_1_1b_chat_v1 \
  --prompt-set months_offset_addition_multitemplate_shuffled_labels_v0 \
  --structure-report
NG_RUN_ROOT=/tmp/ng-tinyllama-z1-tomographic-runs NG_REPORT_ROOT=/tmp/ng-tinyllama-z1-tomographic-reports WANDB_MODE=offline uv run ng-smoke-gpt2 \
  --model-key tinyllama_1_1b_chat_v1 \
  --prompt-set months_offset_addition_multitemplate_answered_v0 \
  --structure-report
NG_RUN_ROOT=/tmp/ng-tinyllama-z1-tomographic-runs NG_REPORT_ROOT=/tmp/ng-tinyllama-z1-tomographic-reports WANDB_MODE=offline uv run ng-smoke-gpt2 \
  --model-key tinyllama_1_1b_chat_v1 \
  --prompt-set months_offset_addition_multitemplate_answered_shuffled_labels_v0 \
  --structure-report
NG_RUN_ROOT=/tmp/ng-tinyllama-z1-tomographic-runs NG_REPORT_ROOT=/tmp/ng-tinyllama-z1-tomographic-reports WANDB_MODE=offline uv run ng-smoke-gpt2 \
  --model-key tinyllama_1_1b_chat_v1 \
  --prompt-set months_offset_addition_multitemplate_choices_v0 \
  --structure-report
NG_RUN_ROOT=/tmp/ng-tinyllama-z1-tomographic-runs NG_REPORT_ROOT=/tmp/ng-tinyllama-z1-tomographic-reports WANDB_MODE=offline uv run ng-smoke-gpt2 \
  --model-key tinyllama_1_1b_chat_v1 \
  --prompt-set months_offset_addition_multitemplate_choices_shuffled_labels_v0 \
  --structure-report
uv run ng-tomographic-scan-readout \
  --repo-root . \
  --plan /tmp/ng-tomographic-scan-plan/tinyllama_z1_tomographic_scan_v0.json \
  --scan-root /tmp/ng-tinyllama-z1-tomographic-runs \
  --output /tmp/ng-tomographic-scan-readout/tinyllama_z1_tomographic_readout_v0.json
uv run ng-tomographic-zoom-targets \
  --readout /tmp/ng-tomographic-scan-readout/tinyllama_z1_tomographic_readout_v0.json \
  --output /tmp/ng-tomographic-zoom-targets/tinyllama_z1_zoom_targets_v0.json
uv run ng-validate-tomographic-zoom-targets \
  --targets /tmp/ng-tomographic-zoom-targets/tinyllama_z1_zoom_targets_v0.json
uv run pytest \
  tests/test_neural_atlas_ui.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run pytest tests/test_lab_index.py -q
uv run ng-index-lab \
  --repo-root . \
  --scan-root /tmp/ng-cyclic-benchmark-payload \
  --scan-root /tmp/ng-cyclic-benchmark-gates \
  --scan-root /tmp/ng-cyclic-family-diagnostics \
  --scan-root /tmp/ng-cyclic-behavior-diagnostics \
  --scan-root /tmp/ng-cyclic-sno-metric-adapter-package \
  --scan-root /tmp/ng-signature-fidelity-activation-extraction-report \
  --scan-root /tmp/ng-signature-fidelity-activation-observer-gate \
  --scan-root /tmp/ng-signature-fidelity-activation-observer-family-scale-up \
  --output /tmp/ng-lab-index/lab_index.json
uv run ng-model-card \
  --index /tmp/ng-lab-index/lab_index.json \
  --model-key pythia410m \
  --output /tmp/ng-lab-index/pythia410m_model_card.md
uv run ng-lab-dashboard \
  --index /tmp/ng-lab-index/lab_index.json \
  --output /tmp/ng-lab-index/dashboard.html
uv run ng-validate-lab-dashboard \
  --dashboard /tmp/ng-lab-index/dashboard.html \
  --index /tmp/ng-lab-index/lab_index.json
LAB_REPORT_DIR="$(mktemp -d /tmp/ng-lab-report-package.XXXXXX)"
uv run ng-lab-report-package \
  --repo-root . \
  --scan-root /tmp/ng-cyclic-benchmark-payload \
  --scan-root /tmp/ng-cyclic-benchmark-gates \
  --scan-root /tmp/ng-cyclic-family-diagnostics \
  --scan-root /tmp/ng-cyclic-behavior-diagnostics \
  --scan-root /tmp/ng-cyclic-sno-metric-adapter-package \
  --scan-root /tmp/ng-signature-fidelity-activation-extraction-report \
  --scan-root /tmp/ng-signature-fidelity-activation-observer-gate \
  --scan-root /tmp/ng-signature-fidelity-activation-observer-family-scale-up \
  --model-key pythia410m \
  --output-dir "$LAB_REPORT_DIR"
uv run ng-validate-lab-report-package \
  --report-dir "$LAB_REPORT_DIR"
PYTHIA_FAMILY_REPORT_DIR="$(mktemp -d /tmp/ng-lab-report-package-pythia-family.XXXXXX)"
uv run ng-lab-report-package \
  --repo-root . \
  --scan-root "$NG_RUN_ROOT" \
  --scan-root /tmp/ng-model-execution-pythia1b \
  --scan-root /tmp/ng-model-execution-pythia1_4b \
  --scan-root /tmp/ng-model-execution-pythia2_8b \
  --scan-root /tmp/ng-model-execution-pythia6_9b \
  --scan-root /tmp/ng-model-execution-pythia12b \
  --model-key pythia1b \
  --model-key pythia1_4b \
  --model-key pythia2_8b \
  --model-key pythia6_9b \
  --model-key pythia12b \
  --output-dir "$PYTHIA_FAMILY_REPORT_DIR"
uv run ng-validate-lab-report-package \
  --report-dir "$PYTHIA_FAMILY_REPORT_DIR"
uv run ng-pythia-family-smoke-comparison \
  --index "$PYTHIA_FAMILY_REPORT_DIR/lab_index.json" \
  --model-key pythia1b \
  --model-key pythia1_4b \
  --model-key pythia2_8b \
  --model-key pythia6_9b \
  --model-key pythia12b \
  --output-dir /tmp/ng-pythia-family-smoke-comparison
uv run ng-validate-pythia-family-smoke-comparison \
  --report-dir /tmp/ng-pythia-family-smoke-comparison
uv run ng-pythia-layer-sweep-summary \
  --report "$NG_RUN_ROOT/smoke_gpt2_4e73f545ade4e9de/structure_recovery_report.json" \
  --report "$NG_RUN_ROOT/smoke_gpt2_26925ef52c423531/structure_recovery_report.json" \
  --report "$NG_RUN_ROOT/smoke_gpt2_c1397d0b7c8686d5/structure_recovery_report.json" \
  --report "$NG_RUN_ROOT/smoke_gpt2_1900f18ddef4b5ae/structure_recovery_report.json" \
  --report "$NG_RUN_ROOT/smoke_gpt2_676d4a4fa9d6532d/structure_recovery_report.json" \
  --report "$NG_RUN_ROOT/smoke_gpt2_76793f74b4e021ad/structure_recovery_report.json" \
  --output-dir /tmp/ng-pythia2_8b-layer-sweep
uv run ng-validate-pythia-layer-sweep-summary \
  --report-dir /tmp/ng-pythia2_8b-layer-sweep
```

`ng-validate-cluster-manifest` validates the supported cluster-manifest contract, rejects prompt/activation payload fields in supported manifests, and enforces that confirmatory statistical metadata cannot use prompt-level clustering. The JSON schema at [`protocols/cluster_manifest_schema.json`](../protocols/cluster_manifest_schema.json) is kept aligned with this supported validator; if they diverge, the Python validator and tests are the executable source of truth. `ng-synthetic-fixture` generates deterministic circle, line, tree, and destructive-projection reports for synthetic metric sanity checks only. `ng-synthetic-metric-report` emits a scale-fitted Projection Shadow Error sanity report over those synthetic fixture distances and is expected to fail the destructive-projection control. `ng-synthetic-experiment-summary` aggregates the synthetic positive/control split and passes only when circle, line, and tree pass while destructive projection fails. `ng-synthetic-report-package` renders that summary into paired `report.json` and `report.md` artifacts with the same claim class, limitations, and failure taxonomy. `ng-validate-report-package` rejects incomplete or claim-unsafe synthetic report packages. `ng-smoke-gpt2` is an exploratory smoke check. It verifies GPT-2-family, Pythia 70M, Pythia 160M, and Pythia 410M model loading from [`protocols/models/small_causal_lms_v0.json`](../protocols/models/small_causal_lms_v0.json), prompt-set loading, fixed-prompt inference, hidden-state tensor availability, observer-frame metadata, derived pairwise-distance reporting, optional grouped prompt-state aggregation, structure-recovery smoke scoring against a permutation null, local manifest writing, and offline W&B telemetry plumbing. `ng-validate-prompt-set` validates committed exploratory prompt-set fixture contracts, rejects activation/model-output payload fields, requires complete structure-index coverage, and enforces grouped aggregation metadata without running model inference. `ng-validate-smoke-suite-spec` validates versioned smoke suite specs without reading run artifacts, rejects embedded prompt text or activation payloads, and rejects pairs that reuse the same prompt set as both positive and control. `ng-smoke-suite-summary` reads a versioned smoke suite spec such as [`protocols/smoke_suites/letters_multitemplate_v0.json`](../protocols/smoke_suites/letters_multitemplate_v0.json), [`protocols/smoke_suites/letters_multitemplate_pythia70m_v0.json`](../protocols/smoke_suites/letters_multitemplate_pythia70m_v0.json), [`protocols/smoke_suites/letters_multitemplate_pythia160m_v0.json`](../protocols/smoke_suites/letters_multitemplate_pythia160m_v0.json), or [`protocols/smoke_suites/letters_multitemplate_pythia410m_v0.json`](../protocols/smoke_suites/letters_multitemplate_pythia410m_v0.json), discovers matching existing structure-recovery reports under `$NG_RUN_ROOT`, and machine-checks expected positive/control pass/fail splits without recomputing activations. These commands do not validate Projection Shadow on model activations, robust topology recovery, intervention quality, hidden-state semantic correctness, H1/H2, or any production-control claim. Some exploratory positive prompt sets may fail the weak structure gate; a command completing successfully means the report was produced, not that the scientific signal passed.

`ng-synthetic-sensitivity-summary` repeats the synthetic positive/control gate across declared counts and seeds. It reports every condition explicitly; its aggregate pass is a synthetic plumbing check, not standalone model or benchmark evidence. `ng-synthetic-sensitivity-report-package` renders those condition rows into paired `report.json` and `report.md` artifacts. `ng-validate-sensitivity-report-package` rejects missing conditions, aggregate-only Markdown, wrong claim class, missing limitations, and destructive-control failures.

`ng-synthetic-topology-report` emits deterministic threshold-graph signatures for synthetic fixtures. `ng-synthetic-topology-summary` passes only when circle, line, and tree signatures match their expected graph signatures while the destructive-projection control fails. `ng-synthetic-topology-report-package` renders that summary into paired `report.json` and `report.md` artifacts. `ng-validate-topology-report-package` rejects incomplete or claim-unsafe topology packages. These commands are adapter sanity checks only; they do not run persistent homology and do not validate topology recovery on model activations.

`ng-build-known-geometry-generator-validation` executes the Stage 2B line/cycle, preserving/destructive, no-geometry, and out-of-library generator matrix in memory and writes an exact two-file digest-only package outside Git. `ng-validate-known-geometry-generator-validation` either regenerates and validates the matrix in memory or validates a written package by exact file set, canonical protocol binding, deterministic regeneration, semantic seed variation, matched-control lineage, split isolation, observer-target firewall, and file hashes. These commands do not persist coordinates, latent truth, scoring targets, observed frames, metric values, or model outputs. A passing package is generator-software evidence only; Stage 2C analysis-specification, Stage 2D calibration-lock, primary evaluation, replication, and model-facing claims remain blocked.

`ng-validate-known-geometry-analysis-spec` validates the frozen Stage 2C contract against the canonical Stage 2A protocol, formal metric contract, and Stage 2B generator-validation ID and canonical digest. It enforces the `PS_v1` global decision rule, calibration-only objective, deterministic tie-break, exact control constraints, fail-closed policies, 10,000-resample stratified latent-instance cluster bootstrap, separate primary/replication reporting, and the absence of metric values, selected thresholds, scale values, calibration results, and held-out results. This is pre-calibration contract evidence only; Stage 2D must separately compute and freeze the calibration lock before any held-out execution.

`ng-build-known-geometry-calibration-lock` validates the complete Stage 2A-through-2C digest chain, reads only the two preregistered disjoint `CALIBRATION` supports, computes the formal `PS_v1` scale and per-condition scores, enforces the exact hard constraints and deterministic threshold tie-break, and writes an exact two-file package outside Git. `ng-validate-known-geometry-calibration-lock` deterministically recomputes the lock in memory when `--report-dir` is omitted, or validates an outside-Git package by exact file set, hashes, upstream bindings, raw-payload exclusion, and full recomputation when `--report-dir` is supplied. Neither command reads primary or replication instances or runs model inference. A passing lock is calibration-only parameter evidence and does not establish held-out performance, replication, topology, mechanism, behavior alignment, or safety.

`ng-validate-known-geometry-primary-evaluation` validates the Stage 2E evaluator using only `METRIC_TRAINING` fixtures when `--report-dir` is omitted, or validates an existing two-file primary package from persisted metric summaries without reopening primary payloads. `ng-build-known-geometry-primary-evaluation` is the separately guarded one-shot writer: it requires an explicit Stage 2D lock path and `--authorize-one-shot-primary-evaluation`, executes all twelve preregistered primary cases once, and preserves success or failure outside Git. Neither command reads replication fixtures or runs model inference. A passing primary package is held-out synthetic known-geometry evidence only; replication and all model or scientific claims remain blocked.

`ng-validate-known-geometry-v2-redesign` validates the Stage 2F0 post-failure redesign contract against the frozen v1 protocol and analysis-specification digests. It checks exact v1 failure lineage, permanent primary quarantine, disjoint development and reserved v2 seed namespaces, the declared nuisance grid, diagnostic-only ablations, max-margin candidate rule, result-field exclusion, and the absence of every execution authorization. It reads or generates no v1 or v2 payload. A passing contract authorizes only a later outside-Git development sensitivity execution plan.

`ng-build-known-geometry-v2-development-plan` writes the exact two-file Stage 2F1 plan package outside Git. `ng-validate-known-geometry-v2-development-plan` deterministically regenerates and validates the plan in memory when `--report-dir` is omitted, or validates an existing package by exact file set, hash manifest, upstream redesign binding, workload totals, fit/check seed isolation, result-field exclusion, and execution-authority exclusion. Both commands remain payload-free: they do not generate development fixtures, select a numeric scale or threshold, read any v1 primary or reserved v2 payload, or execute model inference. A passing package is pre-execution planning evidence only.

`ng-validate-known-geometry-v2-development-runner` preflights the Stage 2F2 implementation using a deterministic in-memory plan by default, or binds to the exact outside-Git Stage 2F1 package supplied through `--plan-dir`. It validates runner configuration, metric/protocol bindings, workload counts, authorization semantics, and the aggregate-only output contract without calling development generation. `ng-run-known-geometry-v2-development-sensitivity` is the separately guarded execution command and fails before creating its output directory unless `--authorize-v2-development-sensitivity-execution` is present. Existing execution packages can later be validated with `ng-validate-known-geometry-v2-development-runner --plan-dir ... --report-dir ...` without recomputing development payloads. Runner readiness is software evidence only.

`ng-validate-known-geometry-v2-preregistration` validates the Stage 2F3 calibration and held-out contract without reading reserved support. With both external directory arguments it first revalidates the exact Stage 2F1 and passing Stage 2F2 packages, including exact file hashes, but still generates no fixture and selects no numeric scale or threshold. The committed contract admits only the tested procedures, freezes disjoint calibration/primary/replication seeds and workloads, and keeps every future execution behind a separate explicit flag.

`ng-validate-known-geometry-v2-calibration-runner` preflights the Stage 2F4 implementation without generating calibration support, or validates the exact two-file aggregate lock package without recomputation. `ng-run-known-geometry-v2-calibration` is the historical one-shot execution surface; the frozen calibration split has been consumed once and passed, so rerunning or refitting it under the same preregistration is forbidden.

`ng-validate-known-geometry-v2-primary-evaluator` preflights the Stage 2F5 implementation without primary access and can bind that preflight to the exact passing calibration package through `--calibration-package-dir`. It validates the primary seed namespace, workload, frozen-lock requirement, authorization semantics, aggregate-only result contract, and bootstrap configuration. `ng-run-known-geometry-v2-primary-evaluation` is separately guarded by `--authorize-v2-primary-evaluation`; implementation and preflight do not authorize its use. A future execution must preserve pass or failure once, must not refit scale or threshold, and must not access replication support.

Spec-driven `ng-smoke-suite-summary` selects only runs whose manifest `layer_indices` match the suite pair's declared `expected_layer_indices`, then verifies that the selected positive and control reports expose the same layer list. `ng-build-smoke-suite-spec` writes a registry-derived grouped-letter positive/control smoke-suite spec for any current-runner-compatible causal-LM registry entry, including larger Pythia candidates; it rejects gated or plan-only multimodal entries such as Llama 4 Scout. `ng-smoke-suite-report-package` packages a precomputed exploratory smoke suite summary into paired `report.json` and `report.md` artifacts. `ng-validate-smoke-suite-report-package` rejects wrong claim classes, missing pair tables, persisted prompt text, model-revision mismatches, layer-policy mismatches, positive smoke failures, and shuffled-control smoke passes. This is smoke-report packaging only; it does not recompute activations or validate benchmark, SNO, H1/H2, topology, behavior-alignment, or steering claims.

`ng-build-benchmark-run-manifest` deterministically emits a contract-only benchmark run manifest from the model registry, smoke suite spec, split manifest, gate report, and metadata-only activation/behavior/metric-bundle manifests. It binds model identity, layer policy, split/gate IDs, artifact paths, and artifact sha256 hashes without running inference. `ng-validate-benchmark-contract` validates contract-only split-assignment manifests, gate-report fixtures, benchmark run-manifest fixtures, metadata-only activation/behavior/metric-bundle manifest fixtures, and benchmark report-package fixtures before benchmark execution exists. It rejects missing split roles; declared unit, cluster, template, or seed leakage across split roles; missing G1-G7 gate results; nonblocking required gates; benchmark run manifests without required artifact references; invalid layer policies; artifact sha256 mismatches or missing artifact files; split/gate ID mismatches against referenced artifact IDs; activation/behavior/metric-bundle manifests that do not match the collection's run-manifest model, frame, benchmark, or split metadata; metric bundles that do not reference existing activation and behavior manifests; benchmark report packages that omit baselines, positive/negative controls, cluster-aware statistical metadata, G1-G7 gate results, metric-bundle references, limitations, or failure taxonomy; missing metric families; prompt-level statistical units; invalid statistical correction, alpha, effect-size, or resampling-count metadata; non-`lab://` artifact URIs; unsupported artifact storage classes; sensitive prompt, activation, tensor, logits, metric payload, or model-output payload fields; and unsafe claim classifications. `ng-validate-benchmark-report-package` validates a single contract-only report-package fixture. These are benchmark-contract validations only. They do not read model outputs, execute a benchmark, validate Projection Shadow Error or Projection Shadow score on activations, validate topology recovery, prove H1/H2, or support steering claims.

`ng-build-benchmark-emitted-manifests` is a metadata-only writer for benchmark-produced artifact envelopes. It writes activation, behavior, metric-bundle, and benchmark report-package manifests to an output directory from an existing run manifest, gate report, external `lab://` artifact URIs, and sha256 values. It does not copy or commit raw activations, prompts, logits, tensors, model outputs, metrics, or bootstrap samples.

`ng-plan-cyclic-benchmark` writes a contract-aligned execution plan for the first local cyclic benchmark from the run manifest, split manifest, gate report, report package, and public prompt-set fixtures. The default prompt-set surface includes the weekday/month cyclic fixtures, four grouped cyclic replication pairs (`clock_hours`, `compass_octants`, `chromatic_notes`, and `mod10_residues`) with matching shuffled-index controls, and the grouped letter line/topology contrast. Targeted compass/chromatic prompt-surface ablations (`compass_octants_fullword`, `chromatic_notes_symbolic`, and `diatonic_notes`) and operation-based addition diagnostics (`mod10_addition` and `months_offset_addition`) are intentionally excluded from the default surface and must be selected explicitly with paired controls using repeated `--prompt-set` arguments. It validates Pythia 410M model/frame policy, G1-G7 gate coverage, split roles, positive/control prompt-set coverage, and outside-Git artifact policy without running model inference or computing benchmark payloads.

`ng-run-cyclic-benchmark` is the local payload runner for the same Pythia 410M cyclic benchmark contract. It requires the pinned model snapshot to already exist in the configured Hugging Face cache, writes activation `safetensors`, behavior JSONL, metric-bundle JSON, and a payload summary outside Git, and still does not create benchmark evidence until the emitted manifests and report package pass gate validation. Payload filenames are derived from the run-manifest frame policy, for example `final_token_layers_12_24` for the current Pythia 410M contract and `final_token_layers_8_16` for a midpoint/final Pythia 1B policy. It accepts `--device auto|mps|cpu`; `auto` prefers Apple MPS when available and falls back to CPU. It uses the same lab environment contract as the smoke runner: `HF_HUB_CACHE` for local model snapshots, `WANDB_DIR` outside Git, and `WANDB_MODE=offline` by default. The payload summary records run ID, creation timestamp, model snapshot path, Hugging Face cache root, requested/resolved device, W&B telemetry mode/project/entity, artifact paths, artifact checksums, and explicit no-prompt/no-raw-logit/no-raw-activation telemetry flags. W&B logging records only scalar/count/checksum-presence telemetry and run configuration; it does not log prompts, raw activations, logits, or tensor payloads. The unit tests validate its device selection and payload-writing helpers without loading the model.

The exact payload command is intentionally excluded from CI and requires an
already-downloaded pinned snapshot plus explicit local execution intent:

```sh
uv run ng-run-cyclic-benchmark --run-manifest protocols/benchmark_contracts/cyclic_weekday_month_run_manifest_v0.json --split-manifest protocols/benchmark_contracts/cyclic_weekday_month_split_manifest_v0.json --gate-report protocols/benchmark_contracts/cyclic_weekday_month_gate_report_v0.json --report-package protocols/benchmark_contracts/cyclic_weekday_month_benchmark_report_package_v0.json --output-dir /tmp/ng-cyclic-benchmark-payload --hf-hub-cache "$HF_HUB_CACHE" --device auto
```

`ng-plan-model-ladder` is a metadata-only preflight planner for model-family scale-up. It reads the pinned registry, reports default layer policy, Hugging Face snapshot path/presence, current cyclic runner compatibility, and readiness labels. `ng-plan-model-execution` turns one compatible model key into an ordered metadata-only command plan for cache download if needed, prompt-set smoke runs, registry-derived grouped-letter suite spec generation, suite summary rendering, report-package rendering, and report-package validation. Larger Pythia entries are current-runner compatible but may require cache download and device/memory checks before execution. Llama 4 Scout is represented as a plan-only gated multimodal target; it must not be sent through the current `AutoModelForCausalLM` cyclic runner and receives no executable commands until access, local config verification, and a dedicated runner exist. These commands do not run inference, read weights, emit activations, logits, distances, metrics, gates, or upgrade evidence class.

`ng-evaluate-cyclic-benchmark-gates` computes the first conservative G1-G7 gate report for a local cyclic payload without re-running model inference. G3 uses declared `cycle_index`/`line_index` structure metadata for neighbor/non-neighbor separation, requires positive local-order controls to pass and shuffled-index controls to fail, and reports ordered line controls as topology contrasts rather than generic negative controls. G4 now computes a prompt-set-cluster exact relabeling test over positive versus shuffled-control cluster effects; this is intentionally conservative and can fail when the cluster count is too small to reach the declared exact-permutation threshold. G5 now computes a strict topology-specific graph-signature gate from pairwise distance matrices: cycle positives must recover an exact connected 2-regular graph, line contrasts must recover an exact connected line graph, and shuffled controls must fail. G4/G5 failures are valid claim-blocking outputs, not infrastructure failures.

The exact post-payload gate command consumes metadata manifests emitted outside
Git and preserves failed gates as valid outputs:

```sh
uv run ng-evaluate-cyclic-benchmark-gates --repo-root . --execution-plan /tmp/ng-cyclic-benchmark-payload/cyclic_benchmark_execution_plan.json --metric-bundle /tmp/ng-cyclic-benchmark-payload/metrics/metric_bundle.json --split-manifest protocols/benchmark_contracts/cyclic_weekday_month_split_manifest_v0.json --gate-report protocols/benchmark_contracts/cyclic_weekday_month_gate_report_v0.json --run-manifest protocols/benchmark_contracts/cyclic_weekday_month_run_manifest_v0.json --activation-manifest /tmp/ng-benchmark-emitted-manifests/activation_manifest.json --behavior-manifest /tmp/ng-benchmark-emitted-manifests/behavior_manifest.json --metric-bundle-manifest /tmp/ng-benchmark-emitted-manifests/metric_bundle_manifest.json --benchmark-report-package /tmp/ng-benchmark-emitted-manifests/benchmark_report_package.json --output /tmp/ng-cyclic-benchmark-gates/computed_gate_report.json
```

`ng-diagnose-cyclic-families` builds a diagnostic observer report from an existing cyclic benchmark execution plan and metric bundle. It recomputes G3/G4/G5 snapshots, reports per-family local-order margins, declared-edge recall/rank summaries at one, two, and three edge-budget cutoffs, adjacency AUC, nearest false-positive structural-distance profiles, coarse token/prompt surface diagnostics, positive/control pair deltas, and flags such as `positive_cycle_failed`, `shuffled_control_passed`, `multi_token_label_surface`, `abbreviation_fullword_mismatch`, and `sharp_suffix_repetition`. It also decomposes strict G5 failure into diagnostic-only edge-rank recovery, thresholded adjacency recovery, cycle/line shape consistency, and exact graph-signature identity fields. It writes outside Git and uses `diagnostic_not_benchmark_claim`; it does not relax or alter G3, G4, or G5 and does not validate SNO, H1/H2, topology recovery, behavior alignment, or steering claims.

`ng-diagnose-cyclic-behavior` builds a diagnostic observer report from an existing cyclic benchmark execution plan and behavior JSONL payload. It reports per-family exact normalized successor-label or declared operation-result hit rates at top-1, top-3, and top-5 from persisted top-token rows. Modular-addition and cyclic-offset expected labels are read from public prompt-set operation metadata and remain surface-behavior diagnostics only; they do not validate that the model computes arithmetic through a geometric addition module. The report uses `diagnostic_not_benchmark_claim`, does not embed prompt text, logits, activations, hidden states, or raw top-token payload rows, and does not validate SNO, H1/H2, topology recovery, behavior alignment, or steering claims.

`ng-diagnose-cyclic-identity-residual` builds a diagnostic observer report from an existing cyclic benchmark execution plan, metric bundle, and activation `safetensors` payload. For matched identity controls, it subtracts each identity-control distance-unit vector from the corresponding positive-control vector and recomputes local neighbor separation plus declared-edge rank enrichment on the residual frame. This tests whether relation-specific geometry remains after the label-identity manifold is factored out. The report writes outside Git, emits only scalar/rank summaries, uses `diagnostic_not_benchmark_claim`, does not alter G3/G4/G5, does not embed raw activation vectors, distance matrices, prompt text, logits, or model outputs, and does not validate SNO, H1/H2, topology recovery, behavior alignment, or steering claims.

`ng-diagnose-cyclic-abstractions` builds a diagnostic observer report from an existing cyclic benchmark execution plan and metric bundle. For positive cyclic families, it compares activation-distance matrices against hand-authored public abstraction candidates such as cycle distance, line distance, month season clusters, month quarter clusters, weekday workweek/weekend clusters, and matched identity-control geometry when available. It reports scalar correlation-derived fit scores, best abstraction labels, and cycle wraparound edge ranks without embedding raw distance matrices. The report uses `diagnostic_not_benchmark_claim`, does not alter G3/G4/G5, and does not validate SNO, H1/H2, topology recovery, behavior alignment, causal mechanisms, or steering claims.

`ng-diagnose-cyclic-abstraction-decomposition` builds a structural-abstraction tomography diagnostic report from an existing cyclic benchmark execution plan and metric bundle. For positive cyclic families, it fits a ridge-stabilized linear observer-frame decomposition over pairwise activation distances using hand-authored public candidate frames such as cycle distance, line distance, semantic cluster distances, and matched identity-control geometry when available. It reports dominant frames, full and cross-validated R2, leave-one-frame-out delta R2, contribution shares including shared collinear explained variance, cycle delta only when both identity and line frames are present, residual best-frame fits, and candidate-frame collinearity without embedding raw distance matrices. The report uses `diagnostic_not_benchmark_claim`, does not alter G3/G4/G5, and does not validate SNO, H1/H2, topology recovery, behavior alignment, causal mechanisms, or steering claims.

`ng-index-lab` builds a metadata-only local lab index over model registry entries, prompt-set fixtures, local Hugging Face snapshot availability, W&B offline run directories, payload summaries, gate reports, diagnostic summaries, structure-recovery smoke reports, and smoke-suite summaries. It ignores known raw payload schemas and declares `metadata_index_not_benchmark_claim`. For Stage 1 retrospective closure, `--family-disposition-matrix ... --no-artifact-scan` is mandatory as a pair, rejects before any artifact traversal otherwise, disables W&B enumeration and Hugging Face cache probing, requires the frozen canonical matrix at its repository governance path, and indexes only that artifact plus repo contracts. Directly scanned `sno.gate_report.v0` artifacts remain unbound/global because v0 has no typed model-binding relation. The Stage 1 matrix is the explicit hash-, lineage-, and model-attested exception for the historical 6.9B gate reference; a future versioned gate/run relation is required before scanned reports can bind directly. `ng-model-card` renders a structural model card from that index with `structural_model_card_not_benchmark_claim`, model-attested failed-gate visibility, disposition status, readiness labels, limitations, and metadata-only smoke-report summaries. `ng-lab-dashboard` renders a static local HTML dashboard with `metadata_dashboard_not_benchmark_claim`, summary counts, model/cache presence, payload-run metadata, gate failures, disposition exclusions, diagnostic summaries, and smoke-summary rows. `ng-validate-lab-dashboard` validates required safety text and, when an index is supplied, exactly regenerates the dashboard to reject moved, injected, hidden, or cross-model disposition and gate content. `ng-lab-report-package` writes only to an absent or empty destination and emits a metadata-only bundle containing `lab_index.json`, `dashboard.html`, `dashboard_validation.json`, `report_package_manifest.json`, and selected structural model cards. A retrospective package must include exactly one card for each of the eight matrix models. `ng-validate-lab-report-package` checks the exact package tree, rejects symlinks before content reads, validates every declared path, report-package claim class, frozen matrix source binding, Stage 1 no-scan enforcement, exact eight-model coverage, manifest/index agreement, timestamps, and exact regenerated dashboard and model-card content in addition to raw-payload and claim-upgrade leak markers. `ng-pythia-family-smoke-comparison` renders a metadata-only comparison package from a lab index, summarizing Pythia-family positive/control smoke split behavior, selected best-layer scalar metrics, model revisions, and smoke-suite pass flags into `comparison.json` and `comparison.md`. `ng-validate-pythia-family-smoke-comparison` checks expected positive/control split behavior, smoke-suite presence/pass status, package safety text, and obvious raw-payload leak markers. These commands do not render prompt text, logits, activations, hidden states, tensors, top-token payload rows, metric arrays, W&B internals, or model weights, and they do not validate SNO, topology recovery, behavior alignment, arithmetic mechanisms, H1/H2, intervention readiness, or production readiness.

The initial Neural Atlas UI slice is validated with `uv run pytest tests/test_neural_atlas_ui.py tests/test_project_governance.py tests/test_validate_stage.py -q`. The versioned read-model contract at [`../protocols/product_contracts/neural_atlas_ui_read_model_v1.json`](../protocols/product_contracts/neural_atlas_ui_read_model_v1.json) freezes the four independent artifact-validity, gate-outcome, evidence-maturity, and authority axes; field-level source bindings; observer-frame requirements; lineage integrity; raw-payload exclusions; renderer permissions; and no-execution boundary. The workspace contract at [`../protocols/product_contracts/neural_atlas_workspace_manifest_v1.json`](../protocols/product_contracts/neural_atlas_workspace_manifest_v1.json) freezes an exact four-file package and allowlisted local loader. The view-state contract at [`../protocols/product_contracts/neural_atlas_view_state_v1.json`](../protocols/product_contracts/neural_atlas_view_state_v1.json) freezes the metadata-only reviewer state, selection, filter and protocol-order sort, visible source bindings, observer frames, explicit hidden-failure and hidden-missing counts, separately classified reviewer annotations, JSON/printable-HTML/Markdown formats, and `VIEW_ONLY` claim boundary. `src/neural_geometry/neural_atlas_ui.py` adapts the validated Stage 2G v3 aggregate failure review into `sno.neural_atlas_ui_read_model.v1`, validates exact source digests and JSON pointers, rejects lineage cycles, unknown source bindings, pooled split roles, summary drift, observer-frame mutation, and prohibited raw keys, and renders a static interactive Evidence Cockpit with offline export controls and no remote dependencies. The workspace writer emits `index.html`, `neural_atlas_read_model.json`, `validation.json`, and `workspace_manifest.json` to an absent or empty outside-Git directory. The loader rejects undeclared files, unsafe paths, symlinks, digest drift, stale validation receipts, and workspace-identity drift before returning the metadata-only read model. `src/neural_geometry/neural_atlas_view_state.py` separately emits and round-trip validates an exact `validation.json`, `view_state.json`, `view_state.html`, and `view_state.md` review package; it rejects tampering, extra files, symlinks, raw-payload keys, authority changes, claim upgrades, stale receipts, and source-binding drift. The UI state-gallery fixture covers `PASS`, `FAIL`, `ABSTAIN`, `BLOCKED`, `MISSING`, and `NOT_RUN`. These surfaces perform no recursive artifact discovery or research recomputation, read no raw payloads, authorize no retry or execution, and do not establish measurement, model, topology, steering, safety, or scientific validity.

The Neural Atlas Visual alpha is validated with `uv run pytest tests/test_neural_atlas_visuals.py tests/test_neural_atlas_ui.py tests/test_project_governance.py tests/test_validate_stage.py -q`. The additive contract at [`../protocols/product_contracts/neural_atlas_atlas_field_v1.json`](../protocols/product_contracts/neural_atlas_atlas_field_v1.json) freezes presentation-coordinate policy, source-bound mark and stratum fields, Structure/Fracture/Provenance lenses, cosmetic-only motion with reduced-motion support, `VIEW_ONLY` authority, and zero raw-payload or research-recomputation behavior. `src/neural_geometry/neural_atlas_visuals.py` deterministically maps every validated gate into one Atlas Field mark, preserves pass, fail, blocked, abstain, missing, and not-run semantics, validates observer-frame and source-binding digests, escapes derived labels, and renders accessible SVG marks with table-backed evidence inspection. The cockpit view-state export records `ATLAS_FIELD` when that instrument is active. These presentation coordinates are not latent coordinates, proximity is not semantic distance, and the visual does not establish geometry, topology, mechanism, model behavior, or a scientific claim.

Increment 2 is validated with `uv run pytest tests/test_neural_atlas_frame_shadow.py tests/test_project_governance.py tests/test_validate_stage.py -q`. The contract at [`../protocols/product_contracts/neural_atlas_frame_shadow_v1.json`](../protocols/product_contracts/neural_atlas_frame_shadow_v1.json) freezes `sno.neural_atlas_frame_shadow_read_model.v1`, preserving/destructive/control frame roles, pairwise compatibility, source-bound interval cells, separate topology decisions, nonmeasured-cell null semantics, exact package files, prohibited raw fields, `VIEW_ONLY` authority, and zero recomputation. `src/neural_geometry/neural_atlas_frame_shadow.py` adapts only the deterministic metadata fixture at `tests/fixtures/neural_atlas/frame_shadow_gallery_v1.json`; renders A/B Frame Explorer, aggregate Shadow Map, evidence inspector, and table equivalents; and writes an exact four-file outside-Git package. Validation rejects incomplete frame coverage, incompatible-unit drift, interval corruption, value imputation into missing/blocked/abstaining cells, primary/replication pooling, numeric-delta or winner authority, unknown bindings, extra files, symlinks, digest drift, and stale receipts. This is interface-contract evidence only and does not validate SNO metrics, topology recovery, model behavior, scientific geometry, steering, safety, hosted runtime, or production authority.

Observer Parallax is validated with `uv run pytest tests/test_neural_atlas_frame_parallax.py tests/test_neural_atlas_frame_shadow.py tests/test_project_governance.py tests/test_validate_stage.py -q`. The additive contract at [`../protocols/product_contracts/neural_atlas_frame_parallax_v1.json`](../protocols/product_contracts/neural_atlas_frame_parallax_v1.json) freezes independent per-frame axis normalization, endpoint-identity-only connectors, explicit nonmeasured positions, cosmetic-only motion, `VIEW_ONLY` authority, and zero delta, ranking, payload, or research execution behavior. `src/neural_geometry/neural_atlas_frame_parallax.py` deterministically derives two observer planes, ten source-bound metric marks, and five endpoint-identity connectors for every declared frame comparison. Validation rejects plane, coordinate, binding, connector, compatibility, contract-digest, read-model-digest, and authority drift. These visual coordinates are observer-relative presentation only; they do not establish a shared metric space, latent distance, recovered geometry, observer superiority, model behavior, or a scientific claim.

Increment 3 is validated with `uv run pytest tests/test_neural_atlas_atlas_tomology.py tests/test_project_governance.py tests/test_validate_stage.py -q`. The contract at [`../protocols/product_contracts/neural_atlas_atlas_tomology_v1.json`](../protocols/product_contracts/neural_atlas_atlas_tomology_v1.json) freezes `sno.neural_atlas_atlas_tomology_read_model.v1`, rectangular layer/family coverage, allowlisted structural glyph and review states, normalized contribution shares, field-level bindings, exact package files, prohibited raw fields, `VIEW_ONLY` authority, and zero recomputation. `src/neural_geometry/neural_atlas_atlas_tomology.py` adapts only the deterministic metadata fixture at `tests/fixtures/neural_atlas/atlas_tomology_gallery_v1.json`; renders Structural Atlas matrix, layer emergence profiles, contribution shares, pattern catalog, observed transition map, OSTR open registry, evidence inspection, and table equivalents; and writes an exact four-file outside-Git package. Validation rejects incomplete coverage, glyph or observer-frame drift, malformed intervals or shares, imputed unknown/failed values, invalid pattern/transition/registry states, missing negative controls, unknown bindings, prohibited coordinate or activation fields, extra files, symlinks, digest drift, and stale receipts. This is interface-contract evidence only and does not establish discovered structures, mechanisms, causal transitions, true topology, model behavior, steering, safety, hosted runtime, or production authority.

Increment 4 is validated with `uv run pytest tests/test_neural_atlas_reconstruction_playback.py tests/test_project_governance.py tests/test_validate_stage.py -q`. The contract at [`../protocols/product_contracts/neural_atlas_reconstruction_playback_v1.json`](../protocols/product_contracts/neural_atlas_reconstruction_playback_v1.json) freezes `sno.neural_atlas_reconstruction_playback_read_model.v1`, synthetic-playback split isolation, aggregate coverage, inferred-candidate states, held-out diagnostic states, recorded acquisition states, the exact mean-enumerated-action named control, next-observation annotations, field-level bindings, exact package files, prohibited raw geography and model fields, `PLAYBACK_ONLY` authority, and zero live acquisition or recomputation. `src/neural_geometry/neural_atlas_reconstruction_playback.py` adapts only the deterministic metadata fixture at `tests/fixtures/neural_atlas/reconstruction_playback_gallery_v1.json`; renders partial-geography coverage, candidate ranking and ambiguity, held-out diagnostics, one-step entropy playback, active-versus-control summary, next-observation guidance, evidence inspection, and table equivalents; and writes an exact four-file outside-Git package. Validation rejects incomplete coverage, candidate-truth upgrades, malformed ranks, probability or entropy drift, imputation into unscored or not-observed states, named-control claim upgrades, missing failure or insufficient-evidence cases, unknown bindings, prohibited coordinate or raw fields, extra files, symlinks, digest drift, and stale receipts. This is interface-contract evidence only and does not establish reconstruction, latent geometry, topology recovery, model behavior, active-acquisition benefit, steering, safety, hosted runtime, or production authority.

Increment 5 is validated with `uv run pytest tests/test_neural_atlas_product_proof.py tests/test_project_governance.py tests/test_validate_stage.py -q`. The contract at [`../protocols/product_contracts/neural_atlas_product_proof_v1.json`](../protocols/product_contracts/neural_atlas_product_proof_v1.json) freezes the seven-screen acceptance map, both historical and current source-binding vocabularies, four exact HTML snapshot digests, static accessibility and CSP requirements, offline-network rules, deterministic HTML byte budgets, fixture-state expectations, claim-language boundaries, exact four-file review package, and fail-closed go/no-go policy. `src/neural_geometry/neural_atlas_product_proof.py` regenerates all four shipped instrument surfaces from their canonical contracts and fixtures, validates their read models and HTML, audits traceability and package launch instructions, and writes `product_proof_report.json`, `product_proof_report.md`, `local_launch.md`, and `validation.json` only outside Git. The safe gallery now renders `INVALID` artifact validity and the live Observer Parallax field reuses one source-bound SVG across every declared frame pair. The Frame/Parallax surface is 97,854 bytes and the four-surface total is 325,122 bytes, passing the unchanged 100,000-byte individual and 350,000-byte total budgets. Eight audit classes pass; the valid review preserves one failure because no consolidated seven-screen single-versioned bundle exists. Its recommendation therefore remains `NO_GO_BROADER_IMPLEMENTATION`; static accessibility checks are not assistive-technology certification, byte budgets are not runtime telemetry, and the report grants no implementation, execution, scientific, hosted-release, or production authority.

Increment 6 is validated with `uv run pytest tests/test_neural_atlas_bundle.py tests/test_neural_atlas_product_proof.py tests/test_project_governance.py tests/test_validate_stage.py -q`. The contract at [`../protocols/product_contracts/neural_atlas_bundle_v1.json`](../protocols/product_contracts/neural_atlas_bundle_v1.json) freezes the seven local screen routes, exact seven-file package, four source-surface snapshot digests, static byte budgets, offline boundary, `VIEW_ONLY` authority, non-scientific claim class, document language, named navigation, focusable main landmark, skip link, live route status, visible focus, reduced motion, and responsive validation widths of 390, 1024, and 1280 pixels. `src/neural_geometry/neural_atlas_bundle.py` renders a consolidated Overview shell, wraps each unchanged source surface with shared seven-screen navigation, keeps embedded Frames/Shadows and Atlas/Tomology controls synchronized with the canonical hash route, transfers skip-link focus to the main landmark, announces route changes, activates paired instruments from URL hashes or deterministic no-hash fallbacks, exposes the Evidence inspector route, contains narrow layouts with internal scrolling for wide scientific matrices, and writes `index.html`, four instrument HTML files, `manifest.json`, and `validation.json` only outside Git. The exact loader rejects source drift, extra files, symlinks, digest or receipt tampering, external resources, network APIs, embeds, and nonempty destinations. The five HTML documents total 363,629 bytes under the unchanged 375,000-byte bundle budget and each source surface remains under the unchanged 7,000-byte wrapper-overhead budget. With this package present, all nine product-proof audits pass and the static review returns `GO_BROADER_IMPLEMENTATION` with `product_acceptance_ready: true`; the recommendation explicitly leaves `broader_implementation_authorized: false`. Automated markup tests and local browser review are not independent assistive-technology certification or hosted runtime telemetry, and the bundle grants no scientific, execution, hosted-release, or production authority.

Increment 7 is validated with `uv run pytest tests/test_neural_atlas_release_review.py tests/test_neural_atlas_bundle.py tests/test_neural_atlas_product_proof.py tests/test_project_governance.py tests/test_validate_stage.py -q`. The contract at [`../protocols/product_contracts/neural_atlas_release_review_v1.json`](../protocols/product_contracts/neural_atlas_release_review_v1.json) freezes loopback-only bind hosts, eight response-security headers, seven readiness gates, exact 404/405 negative controls, a five-file outside-Git review package, and false hosted, TLS, accessibility-certification, release, production, and scientific authority. `src/neural_geometry/neural_atlas_runtime.py` validates the exact bundle before opening a listener, serves only allowlisted package files, and produces a deterministic seven-route body-hash/content-type/header probe. `src/neural_geometry/neural_atlas_release_review.py` binds that probe to the current 9/9 static product proof and exact bundle manifest, preserves independent assistive-technology review and hosted-environment validation as external blockers, and round-trips `runtime_probe.json`, `release_review.json`, `release_review.md`, `local_runtime_launch.md`, and `validation.json`. The result is `local_pre_release_runtime_ready: true` and `NO_GO_HOSTED_RELEASE`: four gates pass and three remain blocked. It is not hosted-runtime, accessibility-certification, release, production, or scientific evidence.

Increment 8 is validated with `uv run pytest tests/test_neural_atlas_hosted_release_preregistration.py tests/test_neural_atlas_release_review.py tests/test_neural_atlas_bundle.py tests/test_project_governance.py tests/test_validate_stage.py -q`. The contract at [`../protocols/product_contracts/neural_atlas_hosted_release_preregistration_v1.json`](../protocols/product_contracts/neural_atlas_hosted_release_preregistration_v1.json) selects a Vercel `PROTECTED_PREVIEW_FIRST` target, freezes the exact eight-header and seven-route hosted acceptance surface, and defines an independent WCAG 2.2 AA matrix across VoiceOver/Safari, NVDA/Firefox, and keyboard-only Chrome. `src/neural_geometry/neural_atlas_hosted_release_preregistration.py` writes an inert outside-Git deployment package containing the exact validated static bundle, a Vercel configuration, a non-authorizing runbook, and deterministic `NOT_RUN` hosted and independent-review receipt templates. Validators accept the templates as well-formed but incomplete, require exact body hashes, HTTPS, protection, headers, negative checks, reviewer independence, recorded tool versions, every environment/scenario result, and zero critical or serious findings before either external gate can pass. The current result is `READY_FOR_AUTHORIZED_PROTECTED_PREVIEW`, not a deployment or release: host selection, packaging, and review protocol are ready while preview validation, independent review, and release authority remain blocked. Project binding, credentials, DNS, deployment, production promotion, release, and scientific authority remain false.

Increment 9 is validated with `uv run pytest tests/test_neural_atlas_hosted_release_review.py tests/test_neural_atlas_hosted_release_preregistration.py tests/test_neural_atlas_release_review.py tests/test_neural_atlas_bundle.py tests/test_project_governance.py tests/test_validate_stage.py -q`. The contract at [`../protocols/product_contracts/neural_atlas_hosted_release_review_v1.json`](../protocols/product_contracts/neural_atlas_hosted_release_review_v1.json) freezes three external gates and maps malformed receipts and completed rejected receipts to `FAIL`, incomplete receipts to `BLOCKED`, and accepted receipts to `PASS`. `src/neural_geometry/neural_atlas_hosted_release_review.py` validates an exact hosted receipt and the frozen independent WCAG receipt against the current bundle, preserves invalid evidence and valid completed negative evidence rather than dropping either, and writes a five-file outside-Git review package with content hashes and exact-regeneration validation. A completed hosted receipt advances only `hosted_environment_validation`; the current product recommendation then becomes `COMPLETE_INDEPENDENT_ACCESSIBILITY_REVIEW`. Even when both external evidence receipts pass, `release_authority` remains blocked and the recommendation is only `REQUEST_SEPARATE_RELEASE_AUTHORITY`. Production promotion, release, execution, and scientific authority remain false.

Increment 10 is validated with `uv run pytest tests/test_neural_atlas_independent_accessibility_handoff.py tests/test_neural_atlas_hosted_release_review.py tests/test_neural_atlas_hosted_release_preregistration.py tests/test_neural_atlas_bundle.py tests/test_project_governance.py tests/test_validate_stage.py -q`. The contract at [`../protocols/product_contracts/neural_atlas_independent_accessibility_handoff_v1.json`](../protocols/product_contracts/neural_atlas_independent_accessibility_handoff_v1.json) freezes an exact seven-file, outside-Git reviewer handoff bound to an accepted hosted receipt, the protected preview deployment identity, exact route hashes, three environments, 36 scenarios, and the original reviewer-independence requirements. `src/neural_geometry/neural_atlas_independent_accessibility_handoff.py` produces a concise review brief, an offline accessible workbook, an exact `NOT_RUN` receipt template, and content-hash validation. The workbook never prefills success, requires reviewer identity, tool versions, independence attestations, every environment and scenario result, notes for failures, and finding dispositions before export; it computes acceptance from the frozen policy while allowing a complete failed review to export as valid negative evidence. The package is ready only for reviewer assignment and separately authorized bounded access. It does not appoint or contact a reviewer, grant preview access, certify accessibility, promote production, authorize release, or establish scientific evidence.

Increment 11 is validated with `uv run pytest tests/test_neural_atlas_hosted_release_review.py tests/test_neural_atlas_independent_accessibility_handoff.py tests/test_neural_atlas_hosted_release_preregistration.py tests/test_project_governance.py tests/test_validate_stage.py -q`. The operator commands below consume the exact outside-Git bundle, accepted hosted receipt, and returned independent-review receipt; write or validate the existing five-file hosted-release review package; and classify the accessibility intake as `INCOMPLETE_EVIDENCE_PRESERVED`, `MALFORMED_EVIDENCE_PRESERVED`, `VALID_NEGATIVE_EVIDENCE_PRESERVED`, or `ACCEPTED_EVIDENCE`. Malformed and completed negative receipts are preserved rather than discarded, and a valid negative intake command succeeds while the product gate remains `FAIL`. Both commands refuse repository-internal input or output paths and report production-promotion, release, and scientific authority as false.

```bash
uv run ng-neural-atlas-independent-review-intake --repo-root . --bundle-dir /outside-git/neural-atlas-bundle --hosted-receipt /outside-git/hosted_validation_receipt.json --accessibility-receipt /outside-git/independent_accessibility_review_receipt.json --output-dir /outside-git/neural-atlas-independent-review-intake
uv run ng-validate-neural-atlas-independent-review-intake --repo-root . --bundle-dir /outside-git/neural-atlas-bundle --review-dir /outside-git/neural-atlas-independent-review-intake
```

Increment 12 is validated with `uv run pytest tests/test_neural_atlas_independent_review_access.py tests/test_neural_atlas_independent_accessibility_handoff.py tests/test_neural_atlas_hosted_release_review.py tests/test_project_governance.py tests/test_validate_stage.py -q`. The contract at [`../protocols/product_contracts/neural_atlas_independent_review_access_v1.json`](../protocols/product_contracts/neural_atlas_independent_review_access_v1.json) freezes a five-file, outside-Git reviewer-assignment and bounded-access preflight package. It binds the named reviewer, non-reviewer assigner and authorizer, exact protected-preview project and deployment, seven route identities, `GET`/`HEAD` methods, reviewer-independence prechecks, least-privilege acknowledgements, and a maximum 72-hour window. An omitted assignment record produces an exact `NOT_ASSIGNED` template and `AWAITING_REVIEWER_ASSIGNMENT`; a valid completed record produces `READY_FOR_BOUNDED_ACCESS_PROVISIONING`. Self-authorization, wildcard or drifted scope, excessive windows, production access, stale content, unsafe paths, and authority upgrades fail closed before output is written. The package never provisions access and always reports review access, production promotion, release, and scientific authority as false.

```bash
uv run ng-neural-atlas-independent-review-access-preflight --repo-root . --bundle-dir /outside-git/neural-atlas-bundle --handoff-dir /outside-git/neural-atlas-independent-review-handoff --output-dir /outside-git/neural-atlas-independent-review-access-template
uv run ng-neural-atlas-independent-review-access-preflight --repo-root . --bundle-dir /outside-git/neural-atlas-bundle --handoff-dir /outside-git/neural-atlas-independent-review-handoff --assignment-record /outside-git/completed_reviewer_assignment.json --output-dir /outside-git/neural-atlas-independent-review-access-preflight
uv run ng-validate-neural-atlas-independent-review-access-preflight --repo-root . --bundle-dir /outside-git/neural-atlas-bundle --handoff-dir /outside-git/neural-atlas-independent-review-handoff --package-dir /outside-git/neural-atlas-independent-review-access-preflight
```

The platform-shell visual upgrade is validated with `uv run pytest tests/test_neural_atlas_bundle.py tests/test_neural_atlas_product_proof.py tests/test_project_governance.py tests/test_validate_stage.py -q`. The upgrade plan at [`plans/neural-atlas-platform-shell-upgrade-2026-09-01.md`](plans/neural-atlas-platform-shell-upgrade-2026-09-01.md) binds the work to the emerging Horizon mode rail, scope bar, dense observatory palette, and evidence-posture vocabulary without changing the seven routes or four source-surface snapshots. The bundle contract now freezes the 56/224-pixel desktop rail, 800-pixel bottom-dock transition, context bar, evidence-posture rail, text-equivalent Observer Lattice, explicit `INTERFACE_ROUTE_TOPOLOGY_NOT_MEASURED_NEURAL_GEOMETRY` claim label, and `VIEW_ONLY_PRESENTATIONAL_FILTER` lens authority. The five generated HTML documents total exactly 422,242 bytes under a 425,000-byte total budget; `index.html` is 37,311 bytes under a 40,000-byte shell budget, and every frozen surface wrapper remains below the 15,000-byte overhead budget. Presentation lenses change visual emphasis only and perform no ranking, metric computation, inference, evidence promotion, or execution. Because the bundle digests change, prior hosted-validation, reviewer-handoff, or access-preflight receipts are stale for this build and must not be reused. This upgrade performs no deployment, reviewer assignment, access provisioning, production promotion, release, or scientific claim upgrade.

`ng-cyclic-tomography-atlas` builds a metadata-only structural-abstraction tomography atlas from one or more cyclic abstraction-decomposition reports. It emits scalar rows over model key, prompt set, layer, metric, dominant frame, full and cross-validated R2, cycle delta after identity and line, frame contribution shares, and unexplained residual share. The atlas does not recompute activations, distances, gates, or model outputs, writes outside Git, uses `diagnostic_not_benchmark_claim`, and does not validate SNO, H1/H2, topology recovery, behavior alignment, causal mechanisms, intervention readiness, or production readiness.

`ng-cyclic-tomography-atlas-package` renders a tomography atlas into paired `tomography_atlas.json` and `tomography_atlas.md` files outside Git. `ng-validate-cyclic-tomography-atlas-package` checks package completeness, claim classification, required Markdown sections, and obvious raw-payload or claim-upgrade leak markers. These commands are metadata-only reporting surfaces and do not recompute activations, distances, gates, model outputs, or benchmark evidence.

`ng-cyclic-tomology-layer-profile` builds a metadata-only layer-profile diagnostic from a cyclic tomography atlas. It groups scalar atlas rows by model and prompt-set family, selects the best metric row per layer, reports first/last dominant-frame transitions, frame-share deltas, best layers for cycle/line/identity/shared/unexplained components, and best overall layer rows. `ng-cyclic-tomology-layer-profile-package` renders paired `tomology_layer_profile.json` and `tomology_layer_profile.md` files outside Git. `ng-validate-cyclic-tomology-layer-profile-package` checks package completeness, claim classification, required Markdown sections, and obvious raw-payload or claim-upgrade leak markers across both JSON and Markdown. These commands do not recompute activations, distances, gates, model outputs, or benchmark evidence.

`ng-cyclic-tomology-pattern-catalog` builds a metadata-only structural pattern catalog from a tomology layer-profile report. It assigns rule-based diagnostic annotations such as stable frame, frame transition, cycle emergence, line emergence, identity capture, cycle-to-line flattening, line-to-cycle closure, and low-margin competition from scalar layer-profile rows and declared thresholds. `ng-cyclic-tomology-pattern-catalog-package` renders paired `tomology_pattern_catalog.json` and `tomology_pattern_catalog.md` files outside Git. `ng-validate-cyclic-tomology-pattern-catalog-package` checks package completeness, claim classification, source layer-profile claim boundary, required Markdown sections, and obvious raw-payload or claim-upgrade leak markers across both JSON and Markdown. These commands are diagnostic annotations only; they do not train a classifier, recompute activations, distances, gates, model outputs, or benchmark evidence.

`ng-cyclic-tomology-transition-matrix` builds a metadata-only transition diagnostic from a tomology pattern catalog. It orders known Pythia model keys by declared scale, emits per-prompt-set primary-pattern sequences, transition edges, volatility scores, entropy, stable-run lengths, onset models for identity/cycle-to-line/line-to-cycle patterns, and diagnostic phase-transition candidates from pattern/frame/R2 jumps. `ng-cyclic-tomology-transition-matrix-package` renders paired `tomology_transition_matrix.json` and `tomology_transition_matrix.md` files outside Git. `ng-validate-cyclic-tomology-transition-matrix-package` checks package completeness, claim classification, source pattern-catalog claim boundary, required Markdown sections, and obvious raw-payload or claim-upgrade leak markers across both JSON and Markdown. These commands summarize diagnostic pattern dynamics only; they do not recompute activations, distances, gates, model outputs, learned dynamics, causal phase transitions, or benchmark evidence.

`ng-cyclic-tomology-open-registry` builds the Open-Set Tomology Registry from layer-profile, pattern-catalog, and transition-matrix artifacts. It stores observer-frame hypotheses, structural signatures, compatibility assessments, residual indicators, open-set epistemic statuses, novelty reasons, novel-frame candidate groups, recommended next observations, and a claim ledger without forcing closed regime boxes. `ng-cyclic-tomology-open-registry-package` renders paired `open_tomology_registry.json` and `open_tomology_registry.md` files outside Git. `ng-validate-cyclic-tomology-open-registry-package` checks package completeness, source artifact claim boundaries, observer-frame/signature required fields, valid open-set statuses, required Markdown sections, and obvious raw-payload or claim-upgrade leak markers across both JSON and Markdown. These commands preserve self-extensible observer-frame compatibility only; they do not train a surrogate, recompute activations, distances, gates, model outputs, prove new geometries, or validate benchmark evidence.

`ng-signature-fidelity-activation-observer-gate` builds a claim-blocking diagnostic gate over the aligned activation comparison, aligned training comparison, and aligned training sensitivity reports. It checks source contract integrity, grouped split isolation, metadata-to-activation baseline improvement, negative-control readiness, calibration/abstention presence, sensitivity stability, and report claim-boundary completeness. Its validator recomputes each gate's declared pass/fail status from embedded evidence and rejects forged pass states. `ng-signature-fidelity-activation-observer-gate-package` renders the gate report with validation, manifest hashes, and Markdown summary outside Git. These commands do not recompute activations, train a model, read raw payloads, upgrade benchmark evidence, validate SNO, prove latent-state recovery, or authorize steering; failed gates are valid diagnostic outputs.

`ng-signature-fidelity-activation-observer-family-scale-up` builds a metadata-only A10 scale-up report from a model ladder plan and one or more activation observer gate reports keyed by model. It preserves model readiness, cache/snapshot presence, cache-missing blockers, missing gate blockers, failed gate blockers, and ready-for-scale-up rows without executing models or reading payloads. A compatible model with `ready_after_cache_download` is blocked until its pinned snapshot is actually present. `ng-signature-fidelity-activation-observer-family-scale-up-package` renders the family scale-up report with validation, manifest hashes, and Markdown summary outside Git. These commands do not run inference, train observers, recompute gates, read raw payloads, validate cross-model SNO, or authorize product/steering claims.

`ng-signature-fidelity-activation-observer-readout` builds the A10b scientific readout for the current activation observer experiment. It summarizes the aligned activation comparison, aligned training comparison, aligned training sensitivity, activation observer gate, and optional family scale-up readiness report into a metadata-only decision about whether the current experiment is blocked, ready for family-readiness reporting, partially ready for controlled family scale-up, or ready for controlled family scale-up. It explicitly does not start frame-fidelity evidence work, introduce new geometry metrics, run inference, train observers, read raw payloads, or upgrade SNO/benchmark/steering claims.

`ng-signature-fidelity-mfkan-readout` builds the current-experiment readout for the metadata MFKAN-style observer path. It summarizes the training comparison, replay summary, and replay sensitivity into a metadata-only decision about whether to redesign features or labels, simplify to baselines, continue with caution, or compare against activation-observer readouts. It does not implement or validate an actual MFKAN architecture, introduce a new experiment, train new observers, read raw payloads, or upgrade SNO/benchmark/steering claims.

Current validation for docs changes:

`ng-pythia-layer-sweep-summary` renders a metadata-only layer-sweep package from repeated structure-recovery smoke reports, summarizing layer/metric scalar observer-frame rows, best prompt-set rows, aggregate positive/control separation, and control-surface flags into `summary.json` and `summary.md`. `ng-validate-pythia-layer-sweep-summary` checks package completeness, claim class, persisted-prompt flags, and obvious raw-payload leak markers. These commands do not render prompt text, logits, activations, hidden states, tensors, top-token rows, metric arrays, W&B internals, or model weights; they do not validate SNO, topology recovery, behavior alignment, arithmetic mechanisms, H1/H2, intervention readiness, or production readiness.

1. Confirm all markdown files are readable and linked from `README.md` or `docs/README.md`.
2. Confirm internal links resolve by path inspection.
3. Confirm no secrets, credentials, generated dumps, private customer data, or unpublished implementation details were added.
4. Confirm claims in `docs/evidence-map.md` preserve evidence classes and limitations.
5. Confirm plan docs preserve frame registry discipline and do not imply production steering.

Note: the private dual-Mac Thunderbolt worker scripts (`check-dual-mac-thunderbolt.sh`,
`check-dual-mac-worker.sh`, `bootstrap-dual-mac-worker.sh`, `wake-dual-mac-worker.sh`,
`check-dual-mac-clamshell.sh`) are not included in this public release.

### M2-R4 geometry diagnostics report (persistent homology stability + rho_geo alignment)

Builds and validates the deterministic synthetic geometry diagnostics report
(`geometry_diagnostics_report`): circle/line/tree/destructive-projection sentinels,
bottleneck count-stability against the adjacent-chord Hausdorff bound, and
`rho_geo` matched-vs-shuffled behavior alignment. Synthetic conformance only.

```bash
uv run pytest tests/test_geometry_diagnostics_report.py -q
uv run ng-geometry-diagnostics-report \
  --output /tmp/ng-geometry-diagnostics/report.json
uv run ng-validate-geometry-diagnostics-report \
  --report /tmp/ng-geometry-diagnostics/report.json
```

Real cached-model multi-scale diagnostics (metadata-only, offline, outside Git):

```bash
uv run pytest tests/test_real_model_geometry_diagnostics.py -q
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 \
  HF_HOME=$NG_LAB_ROOT/cache/huggingface \
  uv run python scripts/run_real_model_geometry_diagnostics.py \
  --hf-hub-cache $NG_LAB_ROOT/cache/huggingface/hub \
  --output $NG_LAB_ROOT/reports/2026-12-25-m2-geometry-diagnostics
```

The script refuses to write inside the repository, sets `HF_HUB_OFFLINE=1` and
`TRANSFORMERS_OFFLINE=1`, loads only already-cached snapshots with
`local_files_only=True`, computes Vietoris-Rips persistent homology
(`max_dim=1`) with the declared median-pairwise-Euclidean filtration rule and
Hellinger `rho_geo` with a seed-73021 shuffled control, and writes only
metadata-only summaries with SHA-256 bindings (no prompt text, activations,
hidden states, logits, or weights).

### Tomographic MFKAN NG-2d pass-or-retire disposition

Validates the preregistered NG-2d decision contract and replays the rendered
disposition against the digest-bound outside-Git evidence. The gate
`tomographic_mfkan_escalation_gate_v0` is unchanged; no new model inference,
rerun, refit, or gate relaxation is permitted. The disposition was rendered
once on 2026-12-25 as `retired_from_tomographic_observer_line_pending_z3` and
is preserved at `reports/2026-12-24-ng2-bspline-mfkan-evaluation/ng2d_disposition_receipt.json`
(SHA-256 `ddebf7d10d5963e99d9332461a3e8189f67f27841c4db09edb982bfc323e77ae`);
reopening requires a separate Z3-scale preregistration with authorized grouped support.

```bash
uv run pytest tests/test_tomographic_mfkan_ng2d_decision.py -q
uv run ng-validate-tomographic-mfkan-ng2d-decision --repo-root .
uv run ng-validate-tomographic-mfkan-ng2d-decision \
  --repo-root . \
  --lab-root "$NG_LAB_ROOT" \
  --output /outside-git/ng2d-disposition-replay.json
```

The `--lab-root` form deterministically re-renders and verifies the disposition
from the bound reports without writing inside Git; the output destination must
be absent. The NG-2 evaluation and sparsity-ablation documents carry the
2026-12-25 disposition banner.

### M2-R1/M2-E3 external replication kit (authoring inputs only)

Builds and validates a self-contained, digest-bound replication kit for the
frozen `sno.formal_metrics.v1` reference contract. The kit is written outside
Git and contains only authoring inputs: copied source files, expected reference
values, commands, independence rules, stop conditions, and a deprecation
policy. It never contains E3/E4 evidence, performs no model access, and records
the required disposition as `abstain`; an independent external author and an
independence review remain outstanding before any E3/E4 claim.

```bash
uv run pytest tests/test_replication_kit.py tests/test_project_governance.py tests/test_validate_stage.py -q
uv run ng-build-replication-kit \
  --repo-root . \
  --spec protocols/governance/replication_kit_spec_v1.json \
  --output /outside-git/neural-geometry-replication-kit
uv run ng-validate-replication-kit \
  --kit-dir /outside-git/neural-geometry-replication-kit
uv run ng-validate-replication-kit \
  --kit-dir /outside-git/neural-geometry-replication-kit \
  --repo-root . \
  --run-commands
```

The builder refuses output inside the repository, an existing output directory,
and untracked or dirty source files. The validator requires the manifest, file
digests, boundary, command allowlist, and prohibited-marker scan to match, and
`--run-commands` additionally requires repository HEAD to equal
`producer.producer_commit` before executing only allowlisted read-only commands.

## Current exploratory-script checks

Exploratory scripts do not constitute a supported benchmark path. When they are changed before a package manifest exists, use narrow syntax and schema checks such as:

```sh
python3 -m py_compile artifact_contracts.py mlx_extractor_mistral.py
python3 - <<'PY'
import json
from pathlib import Path
json.loads(Path('protocols/cluster_manifest_schema.json').read_text())
PY
```

(The private `setup_dual_mac.sh`, `rpc_server_m5pro.sh`, and `rpc_client_m5max.sh` scripts are not included in this public release.)

These checks only confirm parseability. They do not validate model extraction, distributed inference, artifact correctness, or SNO claims.

## Future executable validation contract

When full benchmark code enters the repo, replace the smoke command with one explicit command group and keep it stable.

Current Python research stack:

```sh
uv run pytest
uv run ng-validate-cluster-manifest tests/fixtures/cluster_manifests/valid_weekday_cluster_v0.json
uv run ng-synthetic-fixture --fixture circle --count 8
uv run ng-synthetic-fixture --fixture line --count 8
uv run ng-synthetic-fixture --fixture tree --count 7
uv run ng-synthetic-fixture --fixture destructive_projection --count 8
uv run ng-synthetic-metric-report --fixture circle --count 8
uv run ng-synthetic-metric-report --fixture line --count 8
uv run ng-synthetic-metric-report --fixture tree --count 7
uv run ng-synthetic-metric-report --fixture destructive_projection --count 8
uv run ng-synthetic-topology-report --fixture circle --count 8
uv run ng-synthetic-topology-report --fixture line --count 8
uv run ng-synthetic-topology-report --fixture tree --count 7
uv run ng-synthetic-topology-report --fixture destructive_projection --count 8
uv run ng-synthetic-topology-summary
uv run ng-synthetic-experiment-summary
uv run ng-synthetic-sensitivity-summary
uv run ng-synthetic-report-package --output-dir /tmp/ng-synthetic-report-package
uv run ng-validate-report-package --report-dir /tmp/ng-synthetic-report-package
uv run ng-synthetic-topology-report-package --output-dir /tmp/ng-synthetic-topology-report-package
uv run ng-validate-topology-report-package --report-dir /tmp/ng-synthetic-topology-report-package
uv run ng-synthetic-sensitivity-report-package --output-dir /tmp/ng-synthetic-sensitivity-report-package
uv run ng-validate-sensitivity-report-package --report-dir /tmp/ng-synthetic-sensitivity-report-package
uv run ng-smoke-gpt2 --model-key gpt2 --prompt-set weekdays_v0 --structure-report
uv run ng-smoke-gpt2 --model-key gpt2 --prompt-set weekdays_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key distilgpt2 --prompt-set weekdays_v0 --structure-report
uv run ng-smoke-gpt2 --model-key distilgpt2 --prompt-set weekdays_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key gpt2 --prompt-set months_v0 --structure-report
uv run ng-smoke-gpt2 --model-key gpt2 --prompt-set months_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key distilgpt2 --prompt-set months_v0 --structure-report
uv run ng-smoke-gpt2 --model-key distilgpt2 --prompt-set months_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key gpt2 --prompt-set letters_v0 --structure-report
uv run ng-smoke-gpt2 --model-key gpt2 --prompt-set letters_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key distilgpt2 --prompt-set letters_v0 --structure-report
uv run ng-smoke-gpt2 --model-key distilgpt2 --prompt-set letters_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key gpt2 --prompt-set letters_multitemplate_v0 --structure-report
uv run ng-smoke-gpt2 --model-key gpt2 --prompt-set letters_multitemplate_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key distilgpt2 --prompt-set letters_multitemplate_v0 --structure-report
uv run ng-smoke-gpt2 --model-key distilgpt2 --prompt-set letters_multitemplate_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia70m --prompt-set weekdays_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia70m --prompt-set weekdays_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia70m --prompt-set months_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia70m --prompt-set months_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia70m --prompt-set letters_multitemplate_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia70m --prompt-set letters_multitemplate_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia160m --prompt-set weekdays_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia160m --prompt-set weekdays_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia160m --prompt-set months_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia160m --prompt-set months_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia160m --prompt-set letters_multitemplate_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia160m --prompt-set letters_multitemplate_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia410m --prompt-set weekdays_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia410m --prompt-set weekdays_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia410m --prompt-set months_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia410m --prompt-set months_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia410m --prompt-set letters_multitemplate_v0 --structure-report
uv run ng-smoke-gpt2 --model-key pythia410m --prompt-set letters_multitemplate_shuffled_labels_v0 --structure-report
uv run ng-validate-prompt-set --all
uv run ng-validate-smoke-suite-spec --suite-spec protocols/smoke_suites/letters_multitemplate_v0.json
uv run ng-validate-smoke-suite-spec --suite-spec protocols/smoke_suites/letters_multitemplate_pythia70m_v0.json
uv run ng-validate-smoke-suite-spec --suite-spec protocols/smoke_suites/letters_multitemplate_pythia160m_v0.json
uv run ng-validate-smoke-suite-spec --suite-spec protocols/smoke_suites/letters_multitemplate_pythia410m_v0.json
uv run ng-smoke-suite-summary --suite-spec protocols/smoke_suites/letters_multitemplate_v0.json --run-root "$NG_RUN_ROOT" \
  --output "$NG_REPORT_ROOT/generated/letters_multitemplate_v0_suite_summary.json"
uv run ng-smoke-suite-summary --suite-spec protocols/smoke_suites/letters_multitemplate_pythia70m_v0.json --run-root "$NG_RUN_ROOT" \
  --output "$NG_REPORT_ROOT/generated/letters_multitemplate_pythia70m_v0_suite_summary.json"
uv run ng-smoke-suite-summary --suite-spec protocols/smoke_suites/letters_multitemplate_pythia160m_v0.json --run-root "$NG_RUN_ROOT" \
  --output "$NG_REPORT_ROOT/generated/letters_multitemplate_pythia160m_v0_suite_summary.json"
uv run ng-smoke-suite-summary --suite-spec protocols/smoke_suites/letters_multitemplate_pythia410m_v0.json --run-root "$NG_RUN_ROOT" \
  --output "$NG_REPORT_ROOT/generated/letters_multitemplate_pythia410m_v0_suite_summary.json"
uv run ng-smoke-suite-report-package --suite-summary "$NG_REPORT_ROOT/generated/letters_multitemplate_v0_suite_summary.json" \
  --output-dir /tmp/ng-smoke-suite-report-package
uv run ng-smoke-suite-report-package --suite-summary "$NG_REPORT_ROOT/generated/letters_multitemplate_pythia70m_v0_suite_summary.json" \
  --output-dir /tmp/ng-smoke-suite-report-package-pythia70m
uv run ng-smoke-suite-report-package --suite-summary "$NG_REPORT_ROOT/generated/letters_multitemplate_pythia160m_v0_suite_summary.json" \
  --output-dir /tmp/ng-smoke-suite-report-package-pythia160m
uv run ng-smoke-suite-report-package --suite-summary "$NG_REPORT_ROOT/generated/letters_multitemplate_pythia410m_v0_suite_summary.json" \
  --output-dir /tmp/ng-smoke-suite-report-package-pythia410m
uv run ng-validate-smoke-suite-report-package --report-dir /tmp/ng-smoke-suite-report-package
uv run ng-validate-smoke-suite-report-package --report-dir /tmp/ng-smoke-suite-report-package-pythia70m
uv run ng-validate-smoke-suite-report-package --report-dir /tmp/ng-smoke-suite-report-package-pythia160m
uv run ng-validate-smoke-suite-report-package --report-dir /tmp/ng-smoke-suite-report-package-pythia410m
uv run ng-build-benchmark-run-manifest \
  --model-registry protocols/models/small_causal_lms_v0.json \
  --model-key pythia410m \
  --smoke-suite-spec protocols/smoke_suites/letters_multitemplate_pythia410m_v0.json \
  --split-manifest protocols/benchmark_contracts/cyclic_weekday_month_split_manifest_v0.json \
  --gate-report protocols/benchmark_contracts/cyclic_weekday_month_gate_report_v0.json \
  --activation-manifest protocols/benchmark_contracts/cyclic_weekday_month_activation_manifest_v0.json \
  --behavior-manifest protocols/benchmark_contracts/cyclic_weekday_month_behavior_manifest_v0.json \
  --metric-bundle-manifest protocols/benchmark_contracts/cyclic_weekday_month_metric_bundle_manifest_v0.json \
  --output protocols/benchmark_contracts/cyclic_weekday_month_run_manifest_v0.json
uv run ng-build-benchmark-emitted-manifests \
  --run-manifest protocols/benchmark_contracts/cyclic_weekday_month_run_manifest_v0.json \
  --gate-report protocols/benchmark_contracts/cyclic_weekday_month_gate_report_v0.json \
  --output-dir /tmp/ng-benchmark-emitted-manifests \
  --cluster-manifest-hash b7fc567e4f68ef53218483130ce4e4925467518da32cfcdb76c21db8a3d72886 \
  --activation-artifact-uri lab://neural-geometry-lab/artifacts/cyclic_weekday_month_v0/pythia410m/activations/final_token_layers_12_24.safetensors \
  --activation-sha256 29041d06f6340ca6cf75c83918ff80de7fc6cc8a4691a4698b16f8328bebb1d7 \
  --behavior-artifact-uri lab://neural-geometry-lab/artifacts/cyclic_weekday_month_v0/pythia410m/behavior/final_token_layers_12_24.jsonl \
  --behavior-sha256 2dc59cf8382eae969256255a18e37daceab165f5f4bbd968f223ae86717b229e \
  --metric-bundle-artifact-uri lab://neural-geometry-lab/artifacts/cyclic_weekday_month_v0/pythia410m/metrics/metric_bundle.json \
  --metric-bundle-sha256 c62e9e740fa39316e027a42f42983725467f338cc1b8b8d441f760d8485a7d2f
uv run ng-validate-benchmark-contract \
  protocols/benchmark_contracts/cyclic_weekday_month_split_manifest_v0.json \
  protocols/benchmark_contracts/cyclic_weekday_month_gate_report_v0.json \
  protocols/benchmark_contracts/cyclic_weekday_month_run_manifest_v0.json \
  protocols/benchmark_contracts/cyclic_weekday_month_activation_manifest_v0.json \
  protocols/benchmark_contracts/cyclic_weekday_month_behavior_manifest_v0.json \
  protocols/benchmark_contracts/cyclic_weekday_month_metric_bundle_manifest_v0.json \
  protocols/benchmark_contracts/cyclic_weekday_month_benchmark_report_package_v0.json
uv run ng-validate-benchmark-report-package \
  protocols/benchmark_contracts/cyclic_weekday_month_benchmark_report_package_v0.json
uv run ng-diagnose-cyclic-families \
  --execution-plan /tmp/ng-cyclic-benchmark-payload/cyclic_benchmark_execution_plan.json \
  --metric-bundle /tmp/ng-cyclic-benchmark-payload/metrics/metric_bundle.json \
  --output /tmp/ng-cyclic-family-diagnostics/cyclic_family_diagnostics.json
```

Recommended if TypeScript product prototype:

```sh
pnpm test
pnpm build
```

Recommended if mixed stack:

```sh
make test
```

Only use `make test` after a Makefile exists and delegates to concrete commands.

## First benchmark validation gates

The first executable SNO benchmark should not pass unless it emits:

- frame metadata
- activation collection manifest
- behavior distribution manifest
- intrinsic distance report
- projection distance report
- Projection Shadow Error and Projection Shadow score
- topology summary
- layer/frame comparison
- simulation-only intervention comparison
- limitations block

The first benchmark artifact set must conform to [`plans/artifact-contracts-plan.md`](plans/artifact-contracts-plan.md) before any result is used in a research or product claim.

## Safety gate for steering

No production steering claim is valid until benchmark results include:

- natural trajectory baseline
- linear steering baseline
- geometry-aware steering path
- off-target behavior metric
- fluency/degradation metric where relevant
- repeated runs across prompt perturbations
- stated model, layer, token position, and intervention family

### Exploratory 410M-versus-12B capacity-jump preregistration

This is a separate payload-free hypothesis contract, not a Stage 2G retry or a
way around the consumed v3 failure. It freezes the exact Pythia snapshots,
matched midpoint/final observer depths, five positive/control prompt families,
equal search budget, continuous endpoints, multiplicity control, interpretation
matrix, and fail-closed memory/swap stops. Validation reads the committed model
registry and hashes the static v3 failure review; it does not read Stage 2G
support, model caches, activations, metrics, or payloads and authorizes no model
load.

```sh
uv run pytest \
  tests/test_capacity_jump_preregistration.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-capacity-jump-preregistration \
  --repo-root . \
  --spec protocols/measurement_contracts/neural_geometry_capacity_jump_preregistration_v1.json \
  --model-registry protocols/models/small_causal_lms_v0.json \
  --failure-review docs/reviews/stage2g-v3-development-failure-review-2026-08-04.md
uv run python scripts/validate_stage.py capacity-jump-preregistration
```

The payload-free capacity-jump analysis-and-runner contract is validated in the
next section. Execution remains blocked behind guarded runner implementation,
synthetic conformance, and separate authorization.

### Capacity-jump analysis-and-runner contract

This payload-free contract freezes the centered-cosine observer, exact
positive-versus-shuffled continuous statistics, exploratory shape-error
disposition, jackknife max-statistic inference, numeric pocket gates, matched
prompt-forward deduplication, sequential child-process architecture, memory and
swap stops, and aggregate-only output package. Its deterministic sentinel tests
the statistical implementation without reading a model, model cache, hardware
memory, Stage 2G support, or experiment payload.

```sh
uv run pytest \
  tests/test_capacity_jump_analysis_runner_contract.py \
  tests/test_capacity_jump_preregistration.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-capacity-jump-analysis-runner-contract \
  --repo-root . \
  --contract protocols/measurement_contracts/neural_geometry_capacity_jump_analysis_runner_contract_v1.json \
  --preregistration protocols/measurement_contracts/neural_geometry_capacity_jump_preregistration_v1.json \
  --model-registry protocols/models/small_causal_lms_v0.json
uv run python scripts/validate_stage.py capacity-jump-analysis-runner-contract
```

The versioned cell-universe amendment is validated next. It resolves a
preexecution bookkeeping ambiguity before the guarded runner can be treated as
coherent. This contract by itself authorizes no model load or execution.

### Capacity-jump cell-universe amendment

The preregistration counted positive and shuffled-control assignments as 20
cells per model even though its inferential unit and the analysis contract use
one matched model-layer-prompt-family cell. The amendment freezes 10
inferential cells per model, 20 total, while retaining 40 total condition
assignments. Candidate density therefore uses a denominator of 10 per model,
the max-statistic family has 20 hypotheses, and the fixed equal-denominator
design cannot separately identify an opportunity-surface mechanism.

```sh
uv run pytest \
  tests/test_capacity_jump_cell_universe_amendment.py \
  tests/test_capacity_jump_analysis_runner_contract.py \
  tests/test_capacity_jump_preregistration.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-capacity-jump-cell-universe-amendment --repo-root .
uv run python scripts/validate_stage.py capacity-jump-cell-universe-amendment
```

These commands reconstruct the correction from both digest-pinned upstream
contracts and read no cache, hardware, model, activation, metric, or result.
They grant no execution authority and do not reopen Stage 2G.

### Capacity-jump asset-binding contract

The payload-free asset-binding contract freezes both model identities and
revisions, their selected runtime-asset rosters, the future byte-attestation
schema, and filesystem-integrity rules. Its implementation can exercise those
rules only against marker-protected synthetic fake snapshots. It commits no
real model hashes, reads no real cache, and grants no load or one-shot authority.

```sh
uv run pytest \
  tests/test_capacity_jump_asset_binding.py \
  tests/test_capacity_jump_cell_universe_amendment.py \
  tests/test_capacity_jump_analysis_runner_contract.py \
  tests/test_capacity_jump_preregistration.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-capacity-jump-asset-binding --repo-root .
uv run python scripts/validate_stage.py capacity-jump-asset-binding
```

Passing these commands establishes contract and synthetic-conformance behavior
only. A real snapshot byte-attestation package requires a separate
authority-bearing artifact and must be validated before load calibration or
live capacity-jump execution can be considered.

### Capacity-jump guarded runner and synthetic conformance

This stage exercises all 20 frozen model-depth-family cells using deterministic
synthetic activations. It verifies the centered-cosine analysis, jackknife
max-statistic inference, gates, exact aggregate package, deterministic replay,
authorization-first refusal, memory/swap parsers, partial failure receipts, and
tamper rejection. The validation command does not inspect model caches or
hardware memory, load a model, run inference, read Stage 2G support, or grant
one-shot authority.

```sh
uv run pytest \
  tests/test_capacity_jump_runner.py \
  tests/test_capacity_jump_asset_binding.py \
  tests/test_capacity_jump_cell_universe_amendment.py \
  tests/test_capacity_jump_analysis_runner_contract.py \
  tests/test_capacity_jump_preregistration.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-capacity-jump-runner --repo-root .
uv run python scripts/validate_stage.py capacity-jump-runner-conformance
```

The optional package builder writes only deterministic synthetic aggregates to
an absent outside-Git directory. Its validator recomputes the package, so a
tampered result remains invalid even if its manifest is rehashed.

```sh
uv run ng-build-capacity-jump-synthetic-conformance \
  --repo-root . \
  --output-dir /outside-git/capacity-jump-synthetic-conformance
uv run ng-validate-capacity-jump-runner \
  --repo-root . \
  --package-dir /outside-git/capacity-jump-synthetic-conformance
```

### Capacity-jump resource readiness and load-only calibration

The versioned resource amendment corrects two preexecution accounting errors:
it counts only the serialization selected by the Transformers loader, and it
replaces the impossible available-memory estimate with a physical-memory
eligibility screen plus an exact instrumented load-only calibration. The
static validator and synthetic calibrator validator read no model cache or
hardware memory, load no model, and authorize neither calibration nor the
scientific one-shot.

```sh
uv run pytest \
  tests/test_capacity_jump_resource_readiness.py \
  tests/test_capacity_jump_load_calibration.py \
  tests/test_capacity_jump_runner.py \
  tests/test_capacity_jump_asset_binding.py \
  -q
uv run ng-validate-capacity-jump-resource-readiness --repo-root .
uv run ng-validate-capacity-jump-load-calibrator --repo-root .
uv run python scripts/validate_stage.py capacity-jump-resource-readiness
```

The installed calibration command is separately guarded, but it is not ready
for execution under the current asset-binding contract. Before any explicit
load-calibration authorization, a separate authority-bearing real-snapshot
attestation must bind and validate the exact config, tokenizer, index, and
selected weight bytes. The eventual load-only calibration remains limited to a
fresh MPS child with no prompt, forward pass, activation, or logit and does not
consume the scientific one-shot.

```sh
uv run ng-run-capacity-jump-load-calibration \
  --repo-root . \
  --hf-hub-cache /outside-git/huggingface-cache \
  --output-dir /outside-git/capacity-jump-load-calibration \
  --authorize-capacity-jump-load-calibration
```

The installed live command below is a guarded interface, not present authority
to execute. It checks its explicit flag before output, hardware-memory,
model-cache, weight, or model access, then requires a valid non-synthetic passing
calibration from the same host, toolchain, device, and exact pinned weight files.
A separately authorized run publishes an exact five-file outside-Git aggregate
package and preserves operational failure without automatic retry.

```sh
uv run ng-run-capacity-jump \
  --repo-root . \
  --hf-hub-cache /outside-git/huggingface-cache \
  --load-calibration-package-dir /outside-git/capacity-jump-load-calibration \
  --output-dir /outside-git/capacity-jump-live \
  --device mps \
  --authorize-capacity-jump-one-shot
```

Do not invoke the live command until a valid real-snapshot byte attestation is
bound into the calibration and runner packages, a passing exact load-only
calibration is reviewed, current memory/swap state is acceptable, and a new,
separate, explicit one-shot authorization is given. Load calibration and
synthetic conformance are not pocket or scientific evidence, and the runner does
not reopen Stage 2G.

### Execution-backend architecture contract

This payload-free contract separates the proven single-host PyTorch/MPS path,
OpenChamber-managed independent workers, and the guarded llama.cpp RPC
layer-offload prototype. It prevents remote orchestration or Thunderbolt
transport from being reported as pooled unified memory and keeps RPC tomography
blocked until a hidden-state adapter and numerical-equivalence gate exist. The
validator reads no model cache, host state, OpenChamber state, or experiment
payload and grants no execution authority.

```sh
uv run pytest \
  tests/test_execution_backend_architecture.py \
  tests/test_project_governance.py \
  -q
uv run ng-validate-execution-backend-architecture --repo-root .
```

### llama.cpp RPC readiness contract

This payload-free contract converts the experimental dual-Mac RPC idea into a
fail-closed readiness checklist without invoking it. It binds the exact
reference scripts and architecture contract, records the unpinned build,
wildcard listener, illustrative model path, unspecified distribution, and
missing tomography adapter as blockers, and freezes seven required evidence
axes. The validator reads no host, network, OpenChamber, cache, model, or
experiment payload and grants no setup, listener, RPC, or scientific authority.

```sh
uv run pytest \
  tests/test_llama_cpp_rpc_readiness.py \
  tests/test_execution_backend_architecture.py \
  tests/test_project_governance.py \
  -q
uv run ng-validate-llama-cpp-rpc-readiness --repo-root .
```

All readiness axes intentionally remain blocked until a separately authorized
outside-Git manifest binds exact per-host builds and binaries, GGUF provenance,
private-bridge routing and binding, deterministic RPC placement, lifecycle
telemetry, a synthetic-conformant tomography adapter, and preregistered
single-host-versus-RPC equivalence evidence. A passing readiness manifest would
still not authorize a scientific one-shot.

### llama.cpp RPC remediation plan

This payload-free static plan binds the failed read-only inventory, the exact
llama.cpp revision and inspected source hashes, the Pythia-12B and Pythia-70M
model revisions, an F16-first conversion path, the bridge-only RPC topology,
device-order-gated 60/40 placement policy, hidden-state crosswalk, lifecycle
telemetry, and staged equivalence design. It does not clone, build, download,
convert, change a firewall, start a listener, issue a remote command, load a
model, inspect an experiment payload, or authorize scientific execution.

```sh
uv run pytest \
  tests/test_llama_cpp_rpc_remediation_plan.py \
  tests/test_llama_cpp_rpc_readiness.py \
  tests/test_project_governance.py \
  -q
uv run ng-validate-llama-cpp-rpc-remediation-plan --repo-root .
```

The plan keeps numeric equivalence tolerances blocked pending a separate
pre-execution preregistration. Pythia-70M adapter conformance, Pythia-12B F16
load-only calibration, and a Pythia-12B scientific one-shot are distinct future
phases, each requiring its own explicit authority.

### llama.cpp tomography-adapter and equivalence contract

This payload-free contract freezes the adapter interface, exact
Pythia-70M and Pythia-12B hidden-state crosswalks, eight public non-scientific
sentinels, tokenization identity, outside-Git capture packages, vector and
pairwise-geometry metrics, pre-output numerical thresholds, and corruption
controls. It validates contract structure only. The separately governed adapter
runner has now passed exact-revision compile-only validation and an unauthorized
guard probe. No model access, listener, remote command, capture, equivalence
execution, 12B load, or scientific run is authorized.

```sh
uv run pytest \
  tests/test_llama_cpp_tomography_adapter_contract.py \
  tests/test_llama_cpp_rpc_remediation_plan.py \
  tests/test_project_governance.py \
  -q
uv run ng-validate-llama-cpp-tomography-adapter-contract --repo-root .
```

Passing a future equivalence package would mean only that the observer backend
meets the frozen token, vector, and cosine-geometry conformance criteria. It
would make a separately authorized Pythia-12B F16 load-only calibration
eligible for review; it would not authorize that load or a scientific one-shot.

### llama.cpp tomography-adapter runner

The guarded runner binds the exact adapter contract, compile-only receipt, and
pinned public llama.cpp callback surface. Static validation hashes the native
source and receipt and confirms that
the capture authorization guard precedes common argument parsing. Synthetic
validation checks exact token identity, every per-prompt/layer vector gate,
centered pairwise-cosine geometry, two positive controls, and four required
corruptions. Routine repository validation does not configure or compile C++,
inspect a checkout, access a model or tokenizer, connect to RPC, or read
experimental payloads.

```sh
uv run pytest \
  tests/test_llama_cpp_tomography_adapter_runner.py \
  tests/test_llama_cpp_tomography_adapter_contract.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-llama-cpp-tomography-adapter-runner --repo-root .
uv run python scripts/validate_stage.py llama-cpp-tomography-adapter-runner
```

### Pythia-70M reference-capture remediation

The payload-free remediation contract binds the preserved failed capture and
records the locally reproduced MPS materialization mechanism. The repaired
path separates the MPS-to-CPU transfer from the CPU float32 cast and returns an
owned NumPy copy. Capture finalization now fails closed before publishing a
manifest when shape, finiteness, binary16 range, prompt uniqueness, layer
diversity, serialization, or wrong-layer sensitivity is invalid. Equivalence
diagnostic arithmetic uses float64 so gross but finite float32 corruption does
not overflow the control evaluator.

Routine validation reads no experiment payload, uses no MPS device, loads no
model or tokenizer, and grants no reference recapture or equivalence authority.

```sh
uv run pytest \
  tests/test_reference_capture_remediation.py \
  tests/test_llama_cpp_tomography_adapter_runner.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-reference-capture-remediation --repo-root .
uv run python scripts/validate_stage.py reference-capture-remediation
```

### Pythia-70M reference-capture v2 runner

The v2 runner is bound to the exact Pythia-70M revision, source-weight digest,
public sentinels, runtime versions, repaired materialization helper, and
prepublication sanity gates. Its authority guard precedes path resolution,
cache inspection, output creation, and model-library imports. Synthetic tests
exercise atomic success and preserved-failure packages without loading a model.

```sh
uv run pytest \
  tests/test_reference_capture_v2_runner.py \
  tests/test_reference_capture_remediation.py \
  tests/test_llama_cpp_tomography_adapter_runner.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-pythia70m-reference-capture-v2 --repo-root .
uv run python scripts/validate_stage.py reference-capture-v2-runner
```

The following one-shot command is a separately authorized execution surface,
not part of routine validation. The output directory must be absent. A success
authorizes no Stage B evaluation, and a failure is preserved with no automatic
or same-contract retry:

```sh
uv run ng-run-pythia70m-reference-capture-v2 \
  --repo-root . \
  --model-snapshot $NG_LAB_ROOT/cache/huggingface/hub/models--EleutherAI--pythia-70m-deduped/snapshots/e93a9faa9c77e5d09219f6c868bfc7a1bd65593c \
  --output-dir $NG_LAB_ROOT/runs/pythia70m-reference-capture-v2-20260807-v1 \
  --authorize-pythia70m-reference-capture-v2
```

The one-shot above has been consumed and preserved as
`FAIL_REFERENCE_CAPTURE_V2_OPERATIONAL`. Do not invoke it again. The
payload-free failure review binds the exact failure receipt, supersedes staged
materialization as a sufficient remediation, audits the pinned snapshot
statically, compares the historical default-SDPA MPS path, and freezes a
separately authorized three-arm finiteness canary as the next eligible action.
It does not load a model or authorize that canary.

```sh
uv run pytest \
  tests/test_reference_capture_v2_failure_review.py \
  tests/test_reference_capture_v2_runner.py \
  tests/test_reference_capture_remediation.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-pythia70m-reference-capture-v2-failure-review --repo-root .
uv run python scripts/validate_stage.py reference-capture-v2-failure-review
```

### Pythia-70M attention-path finiteness canary

The guarded canary runner binds the preserved v2 failure review and freezes one
public sentinel across CPU-float32 eager, MPS-float16 SDPA, and MPS-float16
eager arms. Routine validation exercises the decision table, authorization
guard order, metadata-only atomic package, operational-failure preservation,
tamper rejection, and authority exclusions using synthetic rows only.

```sh
uv run pytest \
  tests/test_reference_capture_finiteness_canary.py \
  tests/test_reference_capture_v2_failure_review.py \
  tests/test_reference_capture_v2_runner.py \
  tests/test_reference_capture_remediation.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-pythia70m-finiteness-canary --repo-root .
uv run python scripts/validate_stage.py pythia70m-finiteness-canary
```

The following command is the exact historical maximum-three-forward execution
surface consumed on 2026-08-07. It is not part of validation, is preserved for
provenance, and must not be run again under the consumed authorization:

```sh
uv run ng-run-pythia70m-finiteness-canary \
  --repo-root . \
  --model-snapshot $NG_LAB_ROOT/cache/huggingface/hub/models--EleutherAI--pythia-70m-deduped/snapshots/e93a9faa9c77e5d09219f6c868bfc7a1bd65593c \
  --output-dir $NG_LAB_ROOT/runs/pythia70m-attention-path-finiteness-canary-v1 \
  --authorize-pythia70m-attention-path-finiteness-canary-v1
```

The preserved result is `CANARY_EAGER_PATH_DIFFERENTIAL_OBSERVED`: CPU float32
eager and MPS float16 SDPA were finite, while MPS float16 eager became all-NaN
from hidden-state index 4 through the logits. The following payload-free review
validation binds the exact metadata receipt, distinguishes a successful canary
from its numerically invalid arm, and records the code-grounded but unconfirmed
float16 query-key overflow hypothesis:

```sh
uv run pytest \
  tests/test_reference_capture_finiteness_canary_failure_review.py \
  tests/test_reference_capture_finiteness_canary.py \
  tests/test_reference_capture_v2_failure_review.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-pythia70m-finiteness-canary-failure-review --repo-root .
uv run python scripts/validate_stage.py pythia70m-finiteness-canary-failure-review
```

This review does not read the canary package during routine validation and
does not authorize a retry or reference-capture v3 execution. Its next eligible
slice is payload-free reference-capture v3 contract design.

The v3 contract freezes the MPS-float16 SDPA candidate, the existing eight
public sentinels and `[8,3,512]` observer shape, a source-float16 witness, exact
float16-to-float32-to-float16 identity, prompt/layer structure controls, atomic
success/failure packages, and a result-review stop after every outcome:

```sh
uv run pytest \
  tests/test_reference_capture_v3_contract.py \
  tests/test_reference_capture_finiteness_canary_failure_review.py \
  tests/test_reference_capture_finiteness_canary.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-pythia70m-reference-capture-v3-contract --repo-root .
uv run python scripts/validate_stage.py reference-capture-v3-contract
```

These commands read only versioned contracts and documentation. They do not
read the canary package or model cache, import model libraries, implement a v3
runner, load a tokenizer or model, use MPS, perform a forward pass, or write a
capture package. Passing validation authorizes neither runner implementation
nor execution.

The guarded v3 runner and exact-package validator are now implemented against
the frozen contract. Their routine validation is payload-free:

```sh
uv run pytest \
  tests/test_reference_capture_v3_runner.py \
  tests/test_reference_capture_v3_contract.py \
  tests/test_reference_capture_finiteness_canary_failure_review.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-pythia70m-reference-capture-v3-runner --repo-root .
uv run python scripts/validate_stage.py reference-capture-v3-runner
```

This validates guard order, the SDPA and source-float16 materialization path,
frozen gates and controls, exact atomic success/failure packages, file digests,
tamper rejection, downstream authority fields, malformed JSON-valid shape
rejection, symlink and traversal refusal, and cross-artifact provenance using
synthetic arrays only. Injected callbacks are labeled synthetic-only and cannot
validate as live results or consumed one-shot authority. Validation does not
inspect a model cache, import Torch or Transformers, use MPS, perform a forward
pass, or write a real capture.

The real command is intentionally excluded from every repository validation
stage. Its explicit flag is a future one-shot gate, not authorization from this
software slice. Before any authorization, add and review a versioned byte-level
snapshot attestation for the exact config, tokenizer, and weight assets; the
current validator binds the weight digest but only checks the other required
files for presence.

```sh
uv run ng-run-pythia70m-reference-capture-v3 \
  --repo-root . \
  --model-snapshot /outside-git/model-snapshot/e93a9faa9c77e5d09219f6c868bfc7a1bd65593c \
  --output-dir /outside-git/pythia70m-reference-capture-v3-20260809-v1 \
  --authorize-pythia70m-reference-capture-v3-v1
```

Every actual success or failure must stop for a separately versioned result
review. No retry, Stage B evaluation, Pythia-12B load, RPC command, or
scientific claim is authorized.

The following commands exist for later, separately authorized outside-Git
capture handling and equivalence evaluation. Their flags are explicit safety
gates, not standing authority, and these commands are not run by repository
validation:

```sh
uv run ng-finalize-llama-cpp-tomography-capture \
  --capture-dir /outside-git/tomography-capture \
  --authorize-capture-finalization
uv run ng-evaluate-llama-cpp-tomography-equivalence \
  --repo-root . \
  --reference-capture-dir /outside-git/reference-capture \
  --single-host-capture-dir /outside-git/single-host-capture \
  --rpc-capture-dir /outside-git/rpc-capture \
  --output-dir /outside-git/tomography-equivalence \
  --authorize-llama-cpp-tomography-equivalence
```

The native target was compiled outside the project repository against the exact
pinned revision. Its `--authorize-adapter-capture` guard was confirmed before
llama.cpp parses `--rpc` or accesses a model. This compile-only evidence does
not authorize capture.

The observed compile used the following bounded command shape; routine
repository validation does not repeat it:

```sh
uvx --from cmake cmake \
  -S native/llama_cpp_tomography_adapter \
  -B $NG_LAB_ROOT/builds/ng-llama-tomography-adapter-6ea215d171fd31df943bf1ac8227129f2b963160 \
  -DLLAMA_CPP_ROOT=$NG_LAB_ROOT/toolchains/llama.cpp-6ea215d171fd31df943bf1ac8227129f2b963160 \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_SHARED_LIBS=OFF \
  -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TESTS=OFF \
  -DLLAMA_BUILD_EXAMPLES=OFF -DLLAMA_BUILD_TOOLS=OFF \
  -DLLAMA_BUILD_SERVER=OFF -DLLAMA_BUILD_APP=OFF \
  -DLLAMA_BUILD_UI=OFF -DLLAMA_BUILD_MTMD=OFF \
  -DLLAMA_CURL=OFF -DLLAMA_LLGUIDANCE=OFF \
  -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON \
  -DGGML_RPC=ON -DGGML_RPC_RDMA=OFF
uvx --from cmake cmake --build \
  $NG_LAB_ROOT/builds/ng-llama-tomography-adapter-6ea215d171fd31df943bf1ac8227129f2b963160 \
  --target ng-llama-tomography-adapter --parallel 8
```

uv run pytest tests/test_neural_atlas_workspace.py tests/test_neural_atlas_ui.py -q
The initial Neural Atlas UI slice is validated with `uv run pytest tests/test_neural_atlas_ui.py -q`. The versioned contract at [`../protocols/product_contracts/neural_atlas_ui_read_model_v1.json`](../protocols/product_contracts/neural_atlas_ui_read_model_v1.json) freezes the four independent artifact-validity, gate-outcome, evidence-maturity, and authority axes; field-level source bindings; observer-frame requirements; lineage integrity; raw-payload exclusions; renderer permissions; and no-execution boundary. `src/neural_geometry/neural_atlas_ui.py` adapts the validated Stage 2G v3 aggregate failure review into `sno.neural_atlas_ui_read_model.v1`, validates exact source digests and JSON pointers, rejects lineage cycles, unknown source bindings, pooled split roles, summary drift, observer-frame mutation, and prohibited raw keys, and renders a static interactive Evidence Cockpit without remote dependencies. The cockpit keeps failed and blocked states, the no-retry ledger, observer frame, source digests, claim class, and limitations visible; its package writer emits only `index.html`, `neural_atlas_read_model.json`, and `validation.json` to an absent or empty outside-Git directory. The UI state-gallery fixture covers `PASS`, `FAIL`, `ABSTAIN`, `BLOCKED`, `MISSING`, and `NOT_RUN`. These surfaces perform no research recomputation, read no raw payloads, authorize no retry or execution, and do not establish measurement, model, topology, steering, safety, or scientific validity.

The pinned review-workspace slice is validated with `uv run pytest tests/test_neural_atlas_workspace.py tests/test_neural_atlas_ui.py -q`. The additive contract at [`../protocols/product_contracts/neural_atlas_workspace_manifest_v1.json`](../protocols/product_contracts/neural_atlas_workspace_manifest_v1.json) freezes the workspace manifest, exact core and review-package file sets, allowlisted adapters, relative-path and symlink policy, source-index binding, local export policy, reviewer-annotation separation, and zero-authority boundary without changing the frozen UI read-model contract. `src/neural_geometry/neural_atlas_workspace.py` builds and validates metadata-only source indexes and manifests, refuses unknown adapters and files, stops before content reads on structural preflight failures, verifies exact read-model and source-index digests, renders invalid workspaces as quarantine screens, and writes a seven-file outside-Git review package. The package contains the pinned manifest and source index, read model, interactive printable HTML cockpit, deterministic initial review-state JSON, Markdown evidence summary, and validation receipt. Browser-side JSON and Markdown exports preserve the current filter, selected source binding, and a separately classified reviewer annotation; Print HTML uses the same source-bound cockpit. These surfaces do not load raw upstream artifacts, traverse arbitrary paths, recompute research evidence, change gates or claims, or grant execution authority.

The Atlas Field visual-language slice is validated with `uv run pytest tests/test_neural_atlas_visuals.py tests/test_neural_atlas_workspace.py tests/test_neural_atlas_ui.py -q`. The additive contract at [`../protocols/product_contracts/neural_atlas_atlas_field_v1.json`](../protocols/product_contracts/neural_atlas_atlas_field_v1.json) freezes presentation-only coordinates, Structure/Fracture/Provenance lenses, categorical visual strata, cosmetic-only animation with reduced-motion support, exact source-mark fields, limitations, and zero UI authority. `src/neural_geometry/neural_atlas_visuals.py` deterministically derives one scene mark per existing source-bound gate, pins the read-model, visual-contract, and observer-frame digests, and rejects coordinate, binding, stratum, or frame drift. The static SVG instrument keeps failures and authority blocks visually prominent, exposes every mark through the existing Evidence Inspector, and labels all proximity, contour, depth, glow, and motion as non-semantic presentation geometry. It reads no raw payloads, computes no research metric, claims no recovered latent geometry, makes no network request, and adds no execution surface.

```sh
uv run ng-export-neural-atlas-folio-input --validate-synthetic
```
