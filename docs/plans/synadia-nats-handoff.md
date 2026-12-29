# Synadia NATS Handoff

## Goal

Give the Synadia working team the architecture inputs needed to account for Structural Neural Observability, Horizon Geometry Lab, Neural Atlas, and future geometry-aware products in NATS and JetStream planning.

## Boundary

This handoff extracts messaging, persistence, replay, audit, and integration requirements from the current planning docs. It does not define production subject names, deploy runtime services, mutate Synadia infrastructure, or expose private Horizon/DKM algorithms.

## Non-goals

- Do not treat these requirements as final stream, subject, account, or authorization configuration.
- Do not implement cross-repo runtime integration from this repository.
- Do not route live steering or production model-control actions through NATS from this project phase.
- Do not store raw activation tensors, model weights, customer data, or private generated dumps in Git.
- Do not expose private research notebooks or private Horizon/DKM algorithms as event payloads.

## Assumptions

- NATS and JetStream are the preferred runtime substrate for eventing, replay, audit, work queues, and mesh coordination.
- The first executable assets are artifact contracts, synthetic fixtures, metric sanity checks, and report packages.
- Product surfaces consume versioned `report.json` and manifests before direct research-engine integration.
- Runtime subject ownership belongs in the runtime/product repositories, not this planning repo.
- Large generated artifacts should be addressed through object storage or external artifact storage with checksums and provenance, not ordinary message payloads.

## Evidence class

This is a **planned architecture handoff**. It describes future integration requirements and constraints; it does not assert that any NATS, JetStream, or Synadia runtime integration exists.

## System Context

Structural Neural Observability treats every analysis as frame-indexed. Horizon Geometry Lab and Neural Atlas convert frame-indexed research artifacts into product surfaces such as Frame Explorer, Manifold Atlas, Shadow Map, Decision Path Simulator, Structural SLO Console, and Research Report Generator.

The runtime architecture must preserve this invariant:

> No geometry, chart, score, report, path, or product event is valid unless it names the observer frame that produced it.

## Capabilities Synadia Should Account For

### Versioned artifact event flow

The architecture needs event families for lifecycle transitions of:

- frame manifests;
- dataset manifests;
- activation manifests;
- behavior manifests;
- geometry manifests;
- metric reports;
- path reports;
- experiment reports;
- product report packages.

Each artifact event should carry or reference:

- `schema_version`;
- stable artifact ID;
- `frame_id` when applicable;
- source artifact references;
- checksum or content address;
- producer identity;
- creation time;
- evidence class;
- validation status.

### Frame registry lookup

The system needs a frame registry primitive that can resolve a `frame_id` to the full observer-frame declaration:

- system or model boundary;
- layer or state;
- token or time index;
- input distribution;
- projection;
- metric;
- density measure;
- intervention family.

Candidate Synadia mapping:

- JetStream stream for immutable frame publication events;
- NATS KV or compacted view for current frame lookup by `frame_id`;
- strict schema validation before publication.

### Work queue execution

The research workbench and future product services need durable work queues for:

- fixture generation;
- contract validation;
- metric computation;
- topology summary jobs;
- report rendering;
- benchmark execution after gates pass;
- product artifact projection after report schema stabilization.

Work items must reference artifacts and manifests instead of embedding large tensors or generated dumps.

### Report package publication

Product surfaces should consume report packages, not raw private analysis internals.

The architecture should support publication and replay of:

- `report.json` package metadata;
- `report.md` render metadata;
- limitation lists;
- claim-class fields;
- validation failure taxonomy;
- links or checksums for figures and small committed fixtures.

Candidate Synadia mapping:

- JetStream stream for report lifecycle events;
- object storage or external artifact storage for large report attachments;
- content-address references in event payloads.

### Gate, audit, and safety events

The safety model requires machine-readable gate status before stronger claims or runtime surfaces are allowed.

The architecture should account for events carrying:

- `SafetyGateResult` records;
- `GateReport` records;
- G1-G7 status;
- human-review boundary;
- evidence class;
- blocked or failed validation state;
- `simulation_only` status for path or intervention artifacts.

Any future steering-adjacent event must be blocked or marked invalid unless it has `simulation_only: true` during the current project phases.

### Product read models

Future Horizon Geometry Lab surfaces need read models backed by stable artifacts:

- Frame Explorer: frame manifests, metric reports, dataset manifests, model/system manifests.
- Manifold Atlas: geometry manifests, topology reports, density summaries, visualization artifacts.
- Shadow Map: Projection Shadow Error / Projection Shadow score fields, topology distortion reports, coverage reports, frame disagreement reports.
- Decision Path Simulator: path reports, behavior manifests, metric reports, natural trajectory baselines.
- Structural SLO Console: repeated benchmark evidence and domain-specific thresholds.
- Research Report Generator: selected frame, methods, metrics, baselines, limitations, claim classification, reproducibility instructions.

These read models should be derived from report and manifest events. They should not recompute private research internals by default.

## Event Design Requirements

### Required envelope fields

Every event family should have a typed envelope with:

- event ID;
- event type;
- event version;
- schema version;
- producer service;
- produced at timestamp;
- correlation ID;
- causation ID;
- tenant, workspace, or project boundary when applicable;
- artifact IDs referenced or produced;
- `frame_id` when the event concerns geometry, metrics, paths, figures, reports, or product surfaces;
- evidence class;
- validation status;
- payload checksum for externally stored content.

### Payload discipline

- Payloads should be JSON-compatible for contracts and metadata.
- Large tensors, model traces, benchmark dumps, generated figures, and customer data should be stored outside ordinary event payloads.
- Events should reference large artifacts by URI, checksum, storage policy, and provenance.
- Published artifacts are immutable; corrections should publish new versions rather than overwrite old records.

### Replay and retention

The architecture should support replay for:

- rebuilding product read models;
- regenerating report packages;
- auditing claim progression;
- debugging validation failures;
- comparing metric outputs across schema versions.

Retention should distinguish:

- short-lived job progress events;
- durable artifact publication events;
- durable gate and audit events;
- externally governed large artifact storage.

### Subject ownership

This repo should not freeze production subject names. The Synadia/runtime owners should define final names after account, tenant, product, and environment boundaries are known.

The architecture should reserve logical subject families for:

- artifact publication;
- frame registry updates;
- validation and gate reports;
- research workbench jobs;
- benchmark jobs;
- report package publication;
- product read-model updates;
- audit and policy decisions.

## Stream and Storage Planning Inputs

Candidate JetStream stream categories:

- immutable artifact lifecycle stream;
- frame registry event stream;
- validation and gate stream;
- workbench job stream;
- benchmark job stream;
- report package stream;
- product read-model stream;
- audit and policy stream.

Candidate storage primitives:

- JetStream for durable event history and replay;
- NATS KV for current frame and schema lookup views;
- Object Store or external artifact storage for large generated objects;
- work queues for fixture generation, metric computation, report rendering, and benchmark execution.

## Security and Access Boundaries

The architecture should separate access to:

- public or shareable report packages;
- internal manifests and metric reports;
- raw activation and behavior artifacts;
- benchmark outputs;
- gate and audit records;
- private Horizon/DKM implementation data.

Required controls:

- tenant or workspace isolation;
- least-privilege publish and subscribe permissions;
- explicit producer identities;
- audit trail for artifact promotion;
- no unaudited route from analysis events to live control actions;
- redaction policy metadata for activation and behavior artifacts.

## Product Roadmap Hooks

Synadia architecture should account for these phases:

1. Contract baseline: schemas, frame registry, gate reports, validation events.
2. Synthetic fixture workbench: fixture generation jobs and synthetic metric reports.
3. Metric sanity engine: Projection Shadow Error / Projection Shadow score report events and topology summary events.
4. Report package draft: report lifecycle events and read-model rebuilds.
5. First model benchmark: activation and behavior manifest publication with external artifact references.
6. Product artifact handoff: Frame Explorer and Manifold Atlas read models from report artifacts.
7. Later product surfaces: Shadow Map, Decision Path Simulator, Structural SLO Console.

## Open Questions for Synadia Team

- What account, tenant, and environment boundaries should own Neural Geometry and future Horizon Geometry Lab products?
- Should frame registry current-state lookup use NATS KV, a service-backed API, or both?
- What object storage pattern should hold large activation, behavior, figure, and report attachments?
- What stream retention policies should apply to immutable artifacts versus job progress events?
- What schema registry or contract validation mechanism should gate event publication?
- How should product read models be rebuilt from JetStream replay across schema versions?
- What authorization boundary prevents analysis-only path events from becoming live steering commands?
- Which team owns final production subject taxonomy and naming conventions?

## Validation Path

For this handoff:

- read the changed files;
- check local Markdown links;
- search for placeholder-marker drift;
- search for obvious secrets;
- confirm NATS and JetStream language remains planned, not implemented;
- confirm production steering remains prohibited.

## Risks and Rollback

- **Subject freeze too early:** premature names constrain runtime architecture. Control: this handoff defines logical families, not final subject names.
- **Payload bloat:** large model artifacts move through ordinary events. Control: use references, checksums, and external storage for large artifacts.
- **Claim drift:** product read models imply validated science or safety. Control: require evidence class, validation status, and limitations in event envelopes.
- **Control leakage:** path reports become control commands. Control: keep path/intervention events simulation-only until explicit safety gates and policy boundaries exist.
- **Private implementation leakage:** event payloads expose Horizon/DKM algorithms. Control: publish contracts and reports, not private internals.

Rollback is a Git revert while this remains a planning handoff. Runtime rollback must be defined by the Synadia/runtime owners once streams, subjects, and storage policies are implemented.
