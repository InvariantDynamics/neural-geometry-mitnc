# Product Engineering Plan

## Goal

Translate SNO research artifacts into Horizon Geometry Lab and Neural Atlas product surfaces without making unvalidated control claims.

## Boundary

This plan covers product concepts, artifact consumption, module sequencing, and operator workflows. It does not implement product UI or backend services.

## Non-goals

- Do not implement UI, backend services, event subjects, or runtime integration in this phase.
- Do not expose private Horizon/DKM algorithms.
- Do not present simulated paths as recommended actions.
- Do not create production steering affordances.

## Assumptions

- Product surfaces should consume stable `report.json` artifacts before direct research-engine integration.
- Frame identity must remain visible in every product surface.
- TypeScript product code may enter later, but schemas and report fixtures come first.
- Analysis-only copy is a product safety requirement, not decoration.

## Evidence class

This plan is a **planned product-engineering artifact**. It defines module boundaries and acceptance gates; it does not assert product surfaces exist.

## Product principles

- The product consumes versioned SNO artifacts; it does not recompute private research internals by default.
- Every screen shows the active observer frame.
- Every chart carries a limitation and evidence class.
- Steering surfaces default to simulation and comparison.
- Product claims are grounded in benchmark outputs.

## Product modules

### P1: Frame Explorer

Operator question:

> Which observer frame gives the least distorted view of this behavior?

Inputs:

- frame manifests;
- metric reports;
- dataset manifest;
- model/system manifest.

Outputs:

- frame comparison table;
- Projection Shadow Error / Projection Shadow score ranking;
- Stability ranking;
- topology preservation summary;
- warnings for invalid or incomplete frames.

Acceptance gates:

- cannot display geometry without `frame_id`;
- ranks include confidence or stability information;
- UMAP/PCA charts are labeled as projections.

### P2: Manifold Atlas

> SME update note — Research-side tomology outputs are candidate inputs for future Manifold Atlas and Shadow Map read models: layer profiles, pattern catalogs, transition matrices, and OSTR structural signatures. Product code should treat them as metadata-only diagnostic summaries until a stable schema and product field map are frozen.

> ML/AI SME product note — If a learned observer is later added to this module, the UI should show it as a calibrated estimate with uncertainty and abstention, not as the source of the candidate structure label. The label should remain traceable to declared metrics, frame metadata, baselines, controls, and validator status.

Operator question:

> What candidate latent geometry is present under this frame?

Inputs:

- geometry manifests;
- topology reports;
- density summaries;
- visualization artifacts.

Outputs:

- candidate structure label: line, circle, tree, graph, basin, ridge, void, fold, stratified, unknown;
- supporting metrics;
- failure and ambiguity notes.

Acceptance gates:

- every candidate label includes evidence quality;
- low-dimensional chart cannot be the only support;
- unknown is an allowed output.

### P3: Shadow Map

Operator question:

> Where does this observer frame distort the latent system?

Inputs:

- Projection Shadow Error / Projection Shadow score local field;
- topology distortion reports;
- coverage report;
- frame disagreement report.

Outputs:

- high-shadow regions;
- collapsed or hidden dimension notes where known;
- do-not-overinterpret warnings;
- suggested alternate frames.

Acceptance gates:

- shadow claims name projection surface;
- shadow claims identify or bound collapsed dimensions;
- high-shadow regions do not imply causality without experiment.

### P4: Decision Path Simulator

Operator question:

> Which path stays within admissible geometry while producing the target behavior?

Inputs:

- path reports;
- behavior manifests;
- metric reports;
- natural trajectory baselines.

Outputs:

- linear path;
- tangent path;
- geodesic/manifold path;
- behavior-pullback path;
- density-aware path;
- LGDisc-aware path;
- path naturalness comparison.

Acceptance gates:

- simulator cannot execute live steering;
- path family is clearly labeled;
- off-target and degradation metrics shown.

### P5: Structural SLO Console

Operator question:

> Which geometric invariants are inside or outside acceptable bounds?

Candidate SLOs:

- maximum Projection Shadow Error and minimum Projection Shadow score;
- minimum Structural Observability score;
- maximum LGD p95 and maximum LGDisc p95;
- minimum frame stability;
- maximum off-manifold energy;
- minimum topology preservation.

Acceptance gates:

- thresholds are domain-specific and declared;
- alerts include evidence class;
- no automated mitigation without policy gate.

### P6: Research Report Generator

Operator question:

> Can this result survive review?

Outputs:

- selected frame;
- data distribution;
- manifold method;
- metrics;
- baselines;
- figures;
- limitations;
- claim classification;
- reproducibility instructions.

## Product delivery sequence

1. Report Generator first, because it fixes artifact shapes.
2. Frame Explorer second, because frame comparison is the core product primitive.
3. Manifold Atlas third, because it needs stable geometry manifests.
4. Shadow Map fourth, because it needs local Projection Shadow Error / Projection Shadow score fields.
5. Decision Path Simulator fifth, because even simulation-only navigation comparisons require stronger safety controls.
6. Structural SLO Console sixth, because operational thresholds require repeated benchmark evidence.

## Integration posture

Horizon/DKM integration should follow these rules:

- product surfaces consume `report.json` and manifests;
- NATS/JetStream integration remains future work until schemas stabilize;
- shared mesh objects are preferred for cross-repo runtime integration;
- no direct coupling to private research notebooks;
- no production event subject names until runtime repo owns them.

## Validation path

Before product implementation:

- static artifact examples exist;
- report schema has sample fixtures;
- invalid frame fixture fails in predictable way;
- product docs state analysis-only control boundary.

When TypeScript product code exists:

```sh
pnpm test
pnpm build
```

## Risks and rollback

- **Category confusion:** users compare to generic interpretability tools. Control: lead with geometry-aware observability.
- **False precision:** scores look more certain than they are. Control: show confidence, stability, and limitations.
- **Unsafe affordance:** simulator looks like runtime steering. Control: simulation-only UI labeling and policy gate.
- **Private IP leakage:** product docs expose algorithms. Control: only expose contracts and high-level module boundaries.

Rollback is a Git revert for documentation-only sections. Product prototype rollback must preserve report fixtures and safety-copy checks if they become test inputs.
