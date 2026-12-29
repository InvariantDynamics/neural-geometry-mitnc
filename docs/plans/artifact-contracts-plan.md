# Artifact Contracts Plan

## Goal

Define the versioned artifact contracts required to make SNO experiments reproducible, comparable, and product-consumable.

## Boundary

This plan defines contract shapes and lifecycle rules. It does not create final JSON Schemas or runtime code.

## Non-goals

- Do not define a final persisted artifact store.
- Do not commit generated tensors, traces, model weights, or benchmark dumps.
- Do not expose private Horizon/DKM implementation algorithms.
- Do not treat any projected chart as the artifact of record.

## Assumptions

- JSON-compatible manifests are the right first contract surface.
- Small synthetic fixtures may later be committed as golden files.
- Large generated artifacts will stay outside Git with checksums and provenance.
- Product surfaces consume report artifacts rather than raw private analysis internals.

## Evidence class

This plan is a **mixed planning and implementation-status artifact**. Split/gate/run-manifest, metadata-only activation/behavior/metric-bundle, and contract-only benchmark report-package contracts have executable validators; the remaining artifact families are contract intent until code exists.

## Contract principles

- Artifacts are immutable after publication.
- Every artifact declares `schema_version`.
- Every analysis artifact references `frame_id`.
- Every metric artifact references its input geometry artifacts.
- Every product artifact is derived from report artifacts, not raw private analysis internals.
- Generated artifacts must be excluded from source control unless they are small fixtures or intentional golden files.

## Artifact families

> SME update note — The tomology chain adds additional metadata-only artifact families to the contract surface: cyclic abstraction decomposition report, tomography atlas, tomology layer profile, tomology pattern catalog, tomology transition matrix, and OSTR. Each has package and validation commands in [`../validation.md`](../validation.md). These artifacts preserve diagnostic signatures and registry entries without storing raw prompts, activations, logits, tensors, top-token rows, metric arrays, or model outputs in Git.

> ML/AI SME contract note — A future `SignatureFidelityDatasetManifest` should be a metadata-only derivative, not a raw-payload container. Required fields should include source report package IDs, row-level provenance hashes, feature family names, target definition, uncertainty/label-source field, split role, leakage-group ID, baseline registry reference, calibration split, and explicit claim class. Validators should reject raw prompt text, logits, activations, tensor payloads, top-token rows, metric arrays, and any target computed from held-out evaluation labels.

| Artifact | Purpose | Required references |
| --- | --- | --- |
| Frame manifest | Declares observer frame. | none |
| Dataset manifest | Declares prompts, labels, splits, and provenance. | frame manifest |
| Activation manifest | Declares captured hidden states. | frame manifest, dataset manifest, model manifest |
| Behavior manifest | Declares output distributions and probability metric. | frame manifest, dataset manifest, model manifest |
| Geometry manifest | Declares intrinsic geometry approximation. | activation or behavior manifest |
| Metric report | Declares Projection Shadow Error (PSE), Projection Shadow score (PS), SO, LGD, LGDisc, topology, and path metrics. | geometry manifests |
| Path report | Declares path family, constraints, and intervention outputs. | geometry manifests, metric report |
| Experiment report | Human and machine-readable result bundle. | all above |

## Split and gate contracts

The initial executable contract layer now includes contract-only split-assignment, gate-report, deterministic benchmark run-manifest generation, metadata-only activation/behavior/metric-bundle manifest validation, contract-only benchmark report-package validation, metadata-only benchmark-emitted manifest writing, Pythia 410M cyclic benchmark execution planning, and payload-writing helpers through `ng-build-benchmark-run-manifest`, `ng-build-benchmark-emitted-manifests`, `ng-plan-cyclic-benchmark`, `ng-run-cyclic-benchmark`, `ng-validate-benchmark-contract`, and `ng-validate-benchmark-report-package`. Run manifests now require artifact sha256 hashes, validate file existence and hash integrity when paths are resolvable, and cross-check declared `split_manifest_id` and `gate_report_id` against referenced artifact IDs. Activation, behavior, and metric-bundle manifests declare external `lab://` artifact identity without storing payloads in Git. Benchmark report-package fixtures declare baselines, controls, statistics, gate results, metric-bundle references, limitations, and failure taxonomy without storing outputs. Before contract freeze, this layer must expand from fixture-derived validation into benchmark-emitted artifacts with:

- `SplitRole` values for `METRIC_TRAINING`, `CALIBRATION`, `PRIMARY_EVALUATION`, and `REPLICATION`;
- `SplitAssignmentManifest` with prompts, exemplars, templates, seeds, and role assignments;
- `SafetyGateResult` with gate name, threshold, observed value, status, and justification;
- `GateReport` with overall status, human-review fields, and machine-readable G1-G7 results;
- `BenchmarkRunManifest` with model identity, layer/token policy, split/gate references, and required model registry, suite, split, gate, activation, and behavior artifact references;
- metadata-only `ActivationManifest`, `BehaviorManifest`, and `MetricBundleManifest` contracts with model/frame policy, storage class, artifact URI, sha256, cluster-manifest hash, split role, hook point or metric families, normalization where applicable, and statistical metadata fields;
- contract-only `BenchmarkReportPackage` with baselines, controls, statistics, G1-G7 gate results, metric-bundle references, limitations, claim boundary, and failure taxonomy;
- validators that reject split leakage and missing gate outcomes.

The current implementation validates contract shape, split-role coverage, declared unit/cluster/template/seed split isolation, G1-G7 gate-report field completeness, run-manifest model/frame policy shape, deterministic run-manifest rendering, metadata-only activation/behavior/metric-bundle artifact manifests, metadata-only emitted manifest writing, contract-only benchmark report packages, Pythia 410M cyclic execution planning, Pythia 410M payload-writing helpers, artifact/run/report manifest consistency, required artifact references, artifact cluster-manifest hashes, split roles, hook points, normalization policy, metric-family coverage, metric-bundle activation/behavior references, report baselines, controls, statistics, metric-bundle references, failure taxonomy, and statistical metadata only. It is not benchmark evidence and does not validate model outputs, Projection Shadow on activations, topology recovery, H1/H2, or steering claims.

## Frame manifest

Required fields:

```json
{
  "schema_version": "sno.frame.v0",
  "frame_id": "string",
  "system_id": "string",
  "system_kind": "model|agent|operational|synthetic",
  "model_or_runtime_version": "string",
  "layer_or_state": "string",
  "token_or_time_index": "string",
  "input_distribution_id": "string",
  "projection": {"kind": "identity|pca|umap|sae|probe|graph|custom", "params": {}},
  "metric": {"kind": "euclidean|hellinger|fisher|graph_geodesic|custom", "params": {}},
  "density_measure": {"kind": "empirical|kernel|knn|custom", "params": {}},
  "intervention_family": "none|linear|tangent|geodesic|pullback|density_aware|lgd_aware",
  "created_at": "iso8601"
}
```

Rules:

- `frame_id` must be stable for identical frame semantics.
- Projection parameters must be recorded even for visualization-only projections.
- If `projection.kind` is `umap`, the artifact must state whether UMAP is used for visualization only or metric analysis.

## Dataset manifest

Required fields:

- `dataset_id`;
- `domain_kind`;
- `concept_family`;
- `ground_truth_geometry`;
- `prompt_templates`;
- `labels`;
- `split_policy`;
- `seed`;
- `known_leakage_risks`;
- `license_or_source`.

## Activation manifest

Required fields:

- `activation_artifact_id`;
- `frame_id`;
- `dataset_id`;
- `model_id`;
- `capture_method`;
- `tensor_shape`;
- `storage_uri`;
- `checksum`;
- `cluster_manifest_hash`;
- `split_role`;
- `hook_point`;
- `normalization`;
- `statistical_metadata`;
- `sample_count`;
- `redaction_policy`.

## Behavior manifest

Required fields:

- `behavior_artifact_id`;
- `frame_id`;
- `dataset_id`;
- `target_set`;
- `distribution_metric`;
- `logit_policy`;
- `probability_transform`;
- `storage_uri`;
- `checksum`;
- `cluster_manifest_hash`;
- `split_role`;
- `hook_point`;
- `normalization`;
- `statistical_metadata`.

## Metric report

The implemented metadata-only metric-bundle fixture currently requires PS/SO/LGD/OME family coverage through `metric_families`, baseline declarations, cluster-manifest hash, split role, activation/behavior manifest references, statistical metadata, external `lab://` artifact identity, sha256, storage class, limitations, and claim classification. Under the canonical namespace, future metric bundles should distinguish PSE from PS and LGDisc from LGD. The fixture intentionally does not store metric arrays, bootstrap samples, activations, logits, prompts, or model outputs in Git.

Required fields:
```json
{
  "schema_version": "sno.metric_report.v0",
  "metric_report_id": "string",
  "frame_id": "string",
  "projection_shadow": {"value": 0.0, "ci": [0.0, 0.0]},
  "structural_observability": {"value": 0.0, "components": {}},
  "lgd_summary": {"mean": 0.0, "p95": 0.0, "max": 0.0},
  "topology": {"beta_0": 0, "beta_1": 0, "method": "string"},
  "limitations": ["string"]
}
```

## Report package layout

Recommended local artifact layout when code exists:

```text
artifacts/
  experiments/
    <experiment_id>/
      manifests/
      metrics/
      paths/
      figures/
      report.md
      report.json
```

Do not commit large artifacts. Commit only small fixture outputs under `tests/fixtures/` once code exists. The first implemented report-package renderers are `ng-synthetic-report-package` for the synthetic positive/control gate and `ng-synthetic-sensitivity-report-package` for the count/seed sensitivity gate. Use `ng-validate-report-package` and `ng-validate-sensitivity-report-package` to reject incomplete, internally inconsistent, aggregate-only, or claim-unsafe synthetic report packages.

## Compatibility with DKM/Horizon conventions

The artifact lifecycle mirrors Orion/DKM discipline:

- versioned coordinate frames;
- immutable published artifacts;
- slow-time reconstruction separated from fast-time inference;
- scanline/path outputs reference published geometry versions;
- metrics feed calibration rather than overwrite history.

## Validation path

Current validation for the implemented contract subset is executable:

```sh
uv run pytest tests/test_benchmark_contracts.py -q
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
```

Current validation for unimplemented plan sections remains documentation review; implemented contract sections must cite supported commands in `docs/validation.md`:

- confirm internal links resolve;
- confirm no placeholder-marker drift;
- confirm no obvious secret patterns;
- review field names for frame registry discipline.

When schemas exist, each manifest example must validate against the schema and every invalid-frame fixture must fail predictably.

## Risks and rollback

- **Schema drift:** product and research artifacts diverge. Control: version every manifest and route product outputs through report packages.
- **Artifact bloat:** generated data enters Git. Control: keep generated artifact paths ignored unless fixtures are small and intentional.
- **False authority:** contract examples look implemented. Control: keep evidence class explicit until schemas and tests exist.

Rollback for this plan is a Git revert for documentation-only sections. Implemented artifact contracts require validator-preserving rollback that does not erase cited failure reports or metadata-only manifest references.
