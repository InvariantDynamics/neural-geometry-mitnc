# Engineering Master Plan

## Goal

Build the engineering substrate for Structural Neural Observability (SNO) and Horizon Geometry Lab without prematurely implementing production steering or exposing private Horizon/DKM algorithms.

The near-term target is a reproducible research workbench that can ingest model traces, declare observer frames, compute first-pass geometry metrics, compare frame fidelity, and produce defensible experiment reports.

## Boundary

In scope:

- docs-first system design;
- schemas and manifests for frame-indexed analyses;
- known-geometry benchmark execution;
- read-only model/trace analysis;
- product architecture for Horizon Geometry Lab and Neural Atlas;
- validation gates for claims, experiments, and reports.

## Non-goals

Out of scope until explicitly approved:

- production model steering;
- live runtime modification of deployed systems;
- biomedical, safety, or scientific-discovery claims beyond cited evidence;
- cross-repo implementation in DKM, Horizon, or product repos;
- private optimization algorithms for Horizon Geometry Lab.

## Assumptions

- Initial implementation will use Python for research execution.
- Product prototypes may later use TypeScript, but the first engineering asset should be a reproducible benchmark workbench.
- Open-weight model access and activation capture will be treated as external dependencies with recorded provenance.
- DKM/Horizon integration remains a design boundary until schemas and benchmark outputs are stable.

## Evidence class

This plan is **planned engineering work**. It does not assert implementation exists.

> SME update note — Some workstream surfaces now have implementation status beyond this original plan language. In particular, the cyclic tomology chain emits diagnostic metadata artifacts from abstraction decomposition through OSTR. Treat this as an implemented diagnostic workbench slice documented in [`../validation.md`](../validation.md); it does not complete the first model benchmark or authorize product/steering claims.

## System invariants

- Every artifact carries `frame_id`.
- Every `frame_id` resolves to a full observer-frame declaration.
- Every metric declares the intrinsic geometry approximation and the observed geometry used for comparison.
- Every visualization is secondary to intrinsic-distance, topology, held-out, and intervention checks.
- Every report separates evidence, inference, hypothesis, product implication, and limitation.
- Every steering artifact remains simulation or offline analysis until the safety gate passes.

## Workstreams

| Workstream | Purpose | Primary outputs | Dependency |
| --- | --- | --- | --- |
| Artifact contracts | Define frame, activation, behavior, geometry, metric, path, and report manifests. | JSON-schema-ready specs, examples, versioning rules. | First |
| Research workbench | Collect activations and behavior distributions; compute metrics. | Python package, CLI/notebooks, fixtures. | Artifact contracts |
| Benchmark suite | Run known-geometry tasks and report results. | Cyclic benchmark v0, baselines, result artifacts. | Workbench |
| Product prototype | Turn artifacts into product-facing surfaces. | Frame Explorer, Manifold Atlas, Shadow Map, Path Simulator specs/prototypes. | Benchmark outputs |
| Safety and validation | Gate claims and steering surfaces. | Validation ladder, report template, failure taxonomy. | All workstreams |

## Delivery phases

### Phase 0: Planning freeze

Exit criteria:

- artifact contracts documented;
- benchmark protocol documented;
- safety gate documented;
- Validation Trajectory Map and backlog documented;
- validation file updated with planned command contract.

### Phase 1: Research skeleton

Exit criteria:

- Python project initialized;
- frame manifest parser exists;
- synthetic fixture can produce a known circle, line, and tree;
- metric functions run on synthetic fixtures;
- `uv run pytest` passes.

### Phase 2: First model benchmark

Exit criteria:

- one open model selected and documented;
- one cyclic concept family collected;
- activation and behavior manifests emitted;
- Projection Shadow Error / Projection Shadow score and topology summaries emitted;
- baseline comparisons run;
- report generated from template.

### Phase 3: Product artifact handoff

Exit criteria:

- stable report JSON shape;
- product surfaces consume report artifacts without recomputing research internals;
- Frame Explorer and Manifold Atlas prototype views specified or implemented;
- no production steering enabled.

### Phase 4: Expanded benchmark suite

Exit criteria:

- cyclic, sequential, and graph-like domains run;
- operational toy domain defined;
- layer/frame robustness study complete;
- failure-mode report updated.

## Validation path

Current validation:

- read changed docs;
- verify internal links;
- scan for placeholder drift and secrets;
- confirm claim classes are preserved.

Future code validation:

```sh
uv run pytest
uv run ruff check .
```

If TypeScript product prototypes enter this repo:

```sh
pnpm test
pnpm build
```

## Rollback

Rollback for documentation remains a Git revert of the relevant plan commit. Supported code rollback must preserve benchmark fixtures, generated-artifact references, failure reports, and schema contracts that are cited by validators.

## Risks

- **Artifact drift:** metrics and product surfaces diverge. Control: product consumes versioned report artifacts only.
- **Geometry overclaim:** charts become treated as evidence. Control: reports require non-visual validation.
- **Safety creep:** steering moves from simulation to runtime. Control: explicit safety gate and offline-only default.
- **Cross-repo coupling:** DKM/Horizon details leak into public docs. Control: keep private algorithms out of repo docs.
