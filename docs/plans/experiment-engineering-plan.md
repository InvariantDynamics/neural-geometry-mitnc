# Experiment Engineering Plan

## Goal

Make SNO experiments reproducible, comparable, and reviewable by defining specimens, pipelines, baselines, metrics, reports, and failure handling.

## Boundary

This plan covers experiment execution design. It now has a synthetic-only experiment sanity gate, contract-only split/gate validation, and deterministic run-manifest generation plus validation, but it does not implement model benchmark scripts yet.

## Non-goals

- Do not run model benchmarks in this phase.
- Do not select a final model checkpoint before artifact contracts stabilize.
- Do not treat visualization-only geometry as evidence.
- Do not report steering success without off-target, degradation, and baseline measurements.

## Assumptions

- Known-geometry synthetic and cyclic tasks are the lowest-risk first experiments.
- Baseline comparisons must be present before any SNO metric is interpreted.
- Prompt, layer, token position, metric, and seed sensitivity can change conclusions.
- Failure reports are valid benchmark outputs.

## Evidence class

This plan is a **planned experiment-engineering artifact** with one implemented synthetic sanity gate, contract-only benchmark fixture validation, and deterministic run-manifest generation. It defines benchmark protocol and acceptance gates; model benchmark results remain unimplemented.

> SME update note — The experiment pipeline now has implemented cyclic tomology diagnostics with packaging and validators. These diagnostics consume existing payload-derived reports and emit metadata-only atlas/profile/catalog/matrix/registry artifacts. They should be used to organize structural observer hypotheses and failure modes, not to claim benchmark success or steering readiness.

> ML/AI SME experiment note — Future observer-learning experiments must prevent report-family leakage. Splits should be by prompt family, model family/checkpoint, and frame configuration where feasible; random row splits over atlas/profile summaries are insufficient because adjacent rows share payload lineage, thresholds, and report-package generation logic.

> Research SME methods note — Treat every method family as citation-bound and assumption-bound in experiment reports. Graph-geodesic methods require sampling/connectivity checks; diffusion methods require kernel/scale sensitivity; persistent-homology claims require actual PH computation rather than threshold signatures; probability-simplex claims require Hellinger/Fisher citation and target-token policy; learned observer claims require calibration, selective prediction, and grouped split references.

## Implemented synthetic gate

The first executable experiment gate is:

```sh
uv run ng-synthetic-experiment-summary
uv run ng-synthetic-topology-summary
uv run ng-synthetic-sensitivity-summary
uv run ng-synthetic-report-package --output-dir /tmp/ng-synthetic-report-package
uv run ng-validate-report-package --report-dir /tmp/ng-synthetic-report-package
uv run ng-synthetic-sensitivity-report-package --output-dir /tmp/ng-synthetic-sensitivity-report-package
uv run ng-validate-sensitivity-report-package --report-dir /tmp/ng-synthetic-sensitivity-report-package
```

It aggregates deterministic synthetic metric reports and passes only when circle, line, and tree fixtures pass while the destructive-projection control fails. The topology summary applies a deterministic threshold-graph signature adapter to the same synthetic fixtures and expects the destructive projection to fail. The sensitivity summary repeats the metric expectation across declared counts and seeds and keeps every result stratified by condition. The report-package commands render the synthetic gates into paired JSON and Markdown artifacts, and the validators check completeness, condition coverage, claim class, limitations, aggregate-only drift, and destructive-control expectations. Evidence classes are synthetic-only; this is not model evidence and does not validate H1/H2, persistent homology, topology recovery on activations, behavior alignment, or steering.

## Experiment structure

Each experiment has:

1. specimen definition;
2. frame declaration;
3. data collection manifest;
4. geometry construction pipeline;
5. behavior construction pipeline;
6. baselines;
7. metric report;
8. path comparison report;
9. limitations and failure-mode notes.

## Trial specimen

Each trial must declare:

- concept family;
- cluster ID and clustering unit;
- expected geometry;
- prompt/input templates;
- held-out template policy;
- model/system version;
- layer/state under observation;
- token/time index;
- target output set;
- random seed;
- split role;
- known confounds.

No pipeline receives privileged information unavailable under its declared frame.

## Pipelines under comparison

### E1: Natural behavior pipeline

Uses unmodified model outputs to construct behavior geometry.

Produces:

```text
M_y, d_{M_y}, natural trajectory statistics
```

### E2: Activation geometry pipeline

Uses hidden states under a declared frame.

Produces:

```text
M_h, d_{M_h}, density, topology, local tangent summaries
```

### E3: Projection pipeline

Uses observer-frame projections such as PCA, SAE features, probes, UMAP, or output-only metrics.

Produces:

```text
d_F, PS_F, SO_F
```

### E4: Path pipeline

Compares intervention or simulated paths.

Produces:

```text
gamma_lin, gamma_tangent, gamma_M, gamma_pullback, gamma_density, gamma_LGD
```

## Baselines

Minimum baselines:

- random geometry or shuffled labels;
- Euclidean activation distance;
- PCA projection;
- linear probe or concept vector where feasible;
- output-only behavior distance;
- nearest-neighbor graph baseline.

Operational-domain baselines:

- random ranking;
- degree centrality;
- static graph heuristic;
- lead-lag correlation.

## Metrics

| Metric | Purpose | Required output |
| --- | --- | --- |
| Projection Shadow Error (PSE) | Frame distortion/error; lower is better. | global value, local distribution, confidence interval where feasible |
| Projection Shadow score (PS) | Bounded frame-preservation score derived from normalized PSE; higher is better. | value, normalization policy, support/clipping declaration |
| Structural Observability | Composite frame fidelity. | value and components |
| Geodesic correlation | Activation-behavior alignment. | correlation, baseline comparison |
| Topology preservation | Loop/branch/component fidelity. | Betti or equivalent summary, method notes |
| LGD | Local geodesic distortion. | mean, p95, max, top regions |
| LGDisc | Local navigation/guidance disagreement. | mean, p95, max, top regions |
| Path naturalness | Steering/path quality. | off-target mass, smoothness, endpoint accuracy, degradation |
| Stability | Robustness. | perturbation and split deltas |

## Sensitivity analysis

Repeat experiments across:

- prompt templates;
- layers;
- token positions;
- sample sizes;
- projection methods;
- metric choices;
- kNN neighborhood sizes;
- random seeds;
- model checkpoints where feasible.

Results must be stratified by condition. Do not report a single aggregate score without condition tables.

## Report requirements

Each experiment report must include:

- Goal;
- Boundary;
- Non-goals;
- Assumptions;
- Evidence class;
- frame manifest;
- specimen manifest;
- baselines;
- metrics;
- sensitivity analysis;
- limitations;
- failure modes;
- claim classification;
- reproducibility instructions.

## First benchmark protocol

Recommended first benchmark:

```text
name: local_cyclic_weekdays_gpt2_smoke_v0
model: gpt2-small after local dependency setup
concept_family: weekdays
expected_geometry: cycle
behavior_metric: Hellinger distance over weekday token distribution
activation_frames: selected layers and token positions
comparisons: Euclidean, PCA, graph geodesic, fitted circular path
paths: linear vs manifold path, simulation-only
statistical_unit: concept_exemplar_template_seed cluster
negative_control: letters_control_v0
```

Minimum success criteria:

- stable frame manifest;
- behavior distribution manifest;
- activation manifest;
- cluster manifest;
- loop-like geometry under at least one frame;
- destructive projection increases Projection Shadow;
- letters control does not falsely pass cyclic topology or geodesic-advantage checks;
- path comparison shows measurable naturalness difference or documents failure.

## Failure handling

Document failures under named categories:

- no recoverable geometry;
- geometry only appears in visualization;
- topology unstable across prompts;
- behavior manifold does not align with activation manifold;
- linear baseline outperforms geometry-aware path;
- metric sensitivity too high;
- tokenization artifact suspected;
- sample size insufficient.

Failure is a valid result if the report preserves frame and evidence discipline.

## Validation path

Current validation is mixed. Implemented contract, smoke, payload-helper, gate, and diagnostic surfaces are validated through `docs/validation.md`; unimplemented experiment sections still require documentation review:

- confirm internal links resolve;
- confirm no placeholder-marker drift;
- confirm no obvious secret patterns;
- confirm benchmark language remains analysis-only.

When benchmark code exists, validation must include deterministic fixture tests, manifest validation, baseline checks, and report regeneration.

Confirmatory benchmark validation must use cluster-aware permutation or hierarchical bootstrap. Prompt-level resampling is not valid for claim-facing H1/H2 tests.

## Risks and rollback

- **Benchmark leakage:** prompts encode the target geometry too directly. Control: held-out templates and negative controls.
- **Metric fragility:** rankings change under metric choice. Control: sensitivity tables by metric and kNN scale.
- **Control overreach:** path comparisons imply live steering. Control: simulation-only language and safety gate references.

Rollback is a Git revert for documentation-only sections. Benchmark-code rollback must keep failure reports and metadata envelopes if they support later claims.
