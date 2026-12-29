# Horizon Geometry Lab Product Architecture

## Product thesis

Horizon Geometry Lab is a geometry-aware observability workbench for high-dimensional AI, agentic, and operational systems.

It maps latent structure, detects projection distortion, and helps teams understand where linear metrics, probes, dashboards, sparse feature maps, or steering paths are misleading.

## Product / research split

| Layer | Name | Function |
| --- | --- | --- |
| Research pillar | Structural Neural Observability | papers, definitions, metrics, benchmarks, evidence discipline |
| Product pillar | Horizon Geometry Lab | ingestion, frame registry, geometry engine, shadow engine, navigation, reports |
| First module | Neural Atlas | activations, embeddings, logits, prompt families, behavior surfaces, representation geometry, frame comparison, diagnostic reports |
| Extension module | Horizon Agent Observatory | agent traces, tool-use paths, autonomy boundaries, local guidance discordance |
| Extension module | Horizon Scientific Atlas | scientific embeddings, learned biological/physical structure, hypothesis triage |

## Core user questions

- Is this behavior represented linearly, or am I forcing a vector interpretation onto a curved object?
- Do two probes agree because the model is stable, or because both share the same projection artifact?
- Does this proposed navigation path stay on the model's learned manifold under the declared frame?
- Where does the system enter an off-manifold, high-risk, or structurally unobservable region?
- Which layer, prompt frame, or output metric gives the least distorted view of the behavior?
- Does this agent's decision trajectory pass through an unstable region?

## Architecture layers

### 1. Ingestion layer

Inputs:

- activations
- embeddings
- logits and output probability distributions
- prompt metadata
- intervention records
- benchmark contracts, split manifests, gate reports, and diagnostic observer reports
- agent traces and tool-use traces
- incident logs and service telemetry
- service dependency graphs and operational state surfaces

### 2. Frame registry

Every analysis binds to an explicit frame:

```text
F = (system, layer_or_state, token_or_time, projection, metric, sampling_distribution, intervention_family)
```

The registry must support versioning. A geometry without a frame is an invalid artifact.

### 3. Geometry engine

Computes:

- local neighborhoods
- kNN graphs and graph geodesics
- manifold approximations
- tangent spaces
- curvature estimates
- density fields
- topology signals via persistent homology or Mapper-style summaries
- stratification and branching indicators

> Research citation note — Expand persistent homology, Mapper, and diffusion-geometry product language with the foundational citations in `evidence-map.md`. Product surfaces should distinguish method lineage from result validity; citing Mapper or persistent homology does not make a dashboard structure scientifically validated.

### 4. Shadow engine

> SME update note — The research workbench now emits tomology artifacts that are candidate inputs to the Geometry and Shadow engines: tomography atlas rows, layer profiles, pattern catalogs, transition matrices, and OSTR structural signatures. Product surfaces should consume these only as metadata-only diagnostic summaries with claim class and failed-gate visibility. Future OSTR-derived signature/fidelity datasets may feed a surrogate observer module, but that is not implemented product capability.

> ML/AI SME product note — A future surrogate observer should be an advisory read model, not an authority surface. Product contracts should expose input feature provenance, model version, training split, calibration status, abstention reason, and failed-control visibility beside every score. Do not hide low confidence behind a single “geometry quality” number; preserve component scores and frame metadata so users can see whether the signal came from topology, local order, behavior, residual structure, or report-package plumbing.

> Research SME citation note — Product-facing explanations should not cite method names as authority. If a screen mentions persistent homology, Mapper, diffusion geometry, calibration, or selective prediction, it should display the method evidence class, validation status, and a bibliography pointer separate from product claims. The UI should not imply that cited mathematical methods make a specific model result scientifically validated.

Computes:

- Projection Shadow
- metric distortion
- topology distortion
- coverage gaps
- feature fragmentation
- frame disagreement
- off-manifold energy

### 5. Navigation engine

The navigation engine is simulation-only until separate safety gates authorize intervention work.

Computes and compares:

- straight-line paths
- local tangent paths
- manifold/geodesic paths
- density-respecting paths
- behavior-pullback paths
- LGDisc-aware paths
- admissible decision strings

### 6. Interface and reporting layer

Outputs:

- Frame Explorer
- Manifold Atlas
- Shadow Map
- Decision Path Simulator
- Structural SLO Console
- Research Report Generator

## First modules

| Module | Function |
| --- | --- |
| Frame Explorer | Select model, layer, prompt family, metric, projection, and behavior target. Compare resulting geometries. |
| Manifold Atlas | Show discovered structures: circle, line, branch, cluster, void, fold, ridge, basin, stratified region. |
| Shadow Map | Highlight regions where the observer frame distorts intrinsic geometry. |
| Decision Path Simulator | Compare linear, tangent, manifold, pullback, and LGDisc-aware paths in simulation-only mode. |
| Structural SLO Console | Convert geometry metrics into operational thresholds. |
| Research Report Generator | Export selected frame, methods, scores, shadow regions, topology findings, limitations, and intervention comparisons. |

## Validation-first MVP

The first MVP should be deliberately narrow and should start from the executable surfaces already present in this repo:

- one open-weight transformer
- paired cyclic and operation-based concept families
- positive and shuffled-label controls
- declared observer frames over layers and final-token state
- one Projection Shadow Error / Projection Shadow score / topology / local-order diagnostic bundle
- one behavior-gated diagnostic report
- one simulation-only Horizon visual

Recommended flagship demo:

> Structural Neural Observability of Cyclic Concepts in Transformer Representations.

The demo should show that a linear observer frame can suggest a concept is a direction, while Horizon maps the declared structural frame, quantifies distortion and failure regions, and keeps any control comparison in simulation-only mode until safety gates exist.

## Commercial wedge

Do not lead with “interpretability tool.” That category is narrow and crowded.

Lead with:

> Geometry-aware observability for AI systems, agents, and complex operational environments.

Near-term buyer classes:

- AI safety / model behavior teams
- agent platform teams
- scientific AI teams

Best near-term wedge: agent behavior observability, because it connects Horizon's existing product story with the neural-geometry research story without being boxed into pure mechanistic interpretability.

## Safety gate

Production steering is out of scope until validated. Initial product posture is analysis, evaluation, comparison, simulation, and reporting.

## Hosted review boundary

Neural Atlas v1 may be packaged for a protected, static preview only after the
exact bundle has passed local product acceptance. The selected prerelease host
is Vercel because the surrounding product stack already uses it and its static
output, [response-header configuration](https://vercel.com/docs/project-configuration/vercel-json),
and [protected-preview controls](https://vercel.com/docs/deployment-protection)
fit this bundle. The
configuration remains inside an outside-Git deployment package rather than at
the repository root, so merging product code does not publish the Atlas.

The hosted gate remains separate from product acceptance. It requires an exact
HTTPS body-hash and response-header receipt for every route, deployment
protection, negative-path checks, and an independent
[WCAG 2.2](https://www.w3.org/TR/WCAG22/) AA review across
VoiceOver/Safari, NVDA/Firefox, and keyboard-only Chrome. Host selection and a
passing preview do not grant production promotion, DNS, release, execution, or
scientific authority.
