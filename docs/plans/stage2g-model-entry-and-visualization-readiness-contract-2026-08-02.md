# Stage 2G Model-Entry and Visualization Readiness Contract

Date: 2026-08-02

Decision: `MODEL_ENTRY_NOT_YET_AUTHORIZED`

Evidence class: governance and experiment-design contract; no model or new
synthetic payload execution

## Goal

Define the smallest evidence and software boundary that must close before the
first new split-bound model benchmark, while separating that entry gate from
the larger Stage 2 scientific-validation program and from later product UI
work.

## Boundary

This slice adjudicates coverage only. It does not generate fixtures, choose or
refit numeric thresholds, read a reserved split, run inference, authorize a
model, pool primary and replication results, or upgrade synthetic evidence to
a scientific claim.

The Stage 2F v2 line/cycle `PS_v1` pilot is already closed through independent
synthetic replication. Its development, calibration, primary, and replication
splits remain immutable and must not be rerun.

## Decision in plain language

The entire long-horizon Stage 2 family and metric universe does not need to be
completed before learning from one small, tightly governed model benchmark.
The first model run does, however, require two protections that the passing
`PS_v1` pilot does not provide:

1. a held-out observer-frame and topology bridge showing that the proposed
   measurements react correctly to preserving and destructive changes; and
2. a split-bound Stage 3 execution contract that starts with Pythia 70M and
   stops before larger models unless the small-model gates justify continuing.

Until both protections are implemented, validated, and separately authorized,
no new model inference is authorized.

## Current readiness

| Requirement | State | Consequence |
| --- | --- | --- |
| Line/cycle `PS_v1` development, calibration, primary, and replication | Passed once and frozen | Satisfies the distance-preservation pilot only |
| Stage 2G model-entry preregistration | Implemented and validated; canonical digest `5cbde3a1e731f7d66c01eae22a5b9610c554c66c19758a0fbb5d79f9b37f3826` | Binds the payload-free implementation chain |
| Stage 2G deterministic generator | Implemented and validated on 324 nonreserved sentinel cases; canonical digest `0ac2f6aca4e838f70f3a598f6bed43d8ebe3b5b121f91af306db58924bfc5ea6` | Metric-training support was consumed once; remaining role boundaries stay enforced |
| Stage 2G premeasurement analysis and aggregate output schema | Implemented and validated; canonical digest `29629b3095454976a04f5c961543375ea9f41d0db5fadccfd80a401ac4e459de` | Enables UI adapter implementation and guarded execution software, not execution |
| Stage 2G metric-training and calibration runner | Implemented and payload-free-preflight validated; metric-training lock `stage2g_metric_training_lock_9d9e7e159ca1da6eb140` passed once; calibration lock `stage2g_calibration_lock_d45935d44f425f630bd8` failed once | Both consumed splits are immutable; next gate is versioned failure review and redesign without execution |
| Independent observer-frame ranking stability | Calibration gate failed; no held-out evaluation | Blocks model entry |
| Independently validated topology-sensitive adapter | Calibration topology accuracy ranged from `0.0` to `0.222222222222` by nuisance cell | Blocks held-out work, model entry, and any topology claim |
| Split-bound Stage 3 small-model execution contract | Not implemented | Blocks model entry |
| Local metadata-only dashboard | Implemented and validated | Supports design work now, but cannot authorize research |
| Large-model campaign | Not authorized | Remains behind the 70M, 160M, and 410M ladder |

## Minimum Stage 2G model-entry gate

The synthetic measurement slice is now preregistered in
[`known_geometry_stage2g_model_entry_preregistration_v1.json`](../../protocols/measurement_contracts/known_geometry_stage2g_model_entry_preregistration_v1.json).
It reserves fresh, disjoint metric-training, calibration, primary, and
replication seed namespaces, preserves failures, and forbids evaluation-set
tuning. The contract itself generates and reads no support.

### Required family coverage

- stochastic line;
- stochastic cycle;
- stochastic tree as the minimum new branched-topology discriminator;
- no-geometry control; and
- one out-of-library family that must abstain.

Grid, torus-like, broader branched, stratified, density-shifted, and
missing-patch families remain required for broad Stage 2 closure, but they are
not prerequisites for the first 70M model-entry experiment unless the Stage 2G
implementation reveals a failure that makes one of them necessary.

### Required observer-frame and control coverage

- identity and coordinate permutation as preserving frames;
- a frozen seeded random projection with its target dimension declared before
  support is generated;
- edge rewiring and degree-preserving rewiring as topology-destructive frames;
- the existing distance-destroying, no-geometry, and abstention controls; and
- the existing noise and missingness grid at least as severe as the passing
  Stage 2F6 pilot.

### Required measurement bundle

- `PS_v1` and `PSE_v1` for global distance preservation;
- `LGD_v1` for local geodesic distortion on a preregistered local support;
- one versioned topology adapter with a result ID and canonical digest; and
- separate observer-frame stability and topology decisions. A composite
  `SO_v1` value may be reported only as an audit value after all of its bound
  components validate; it is not the entry gate itself.

Neighborhood, spectral, justified-persistence, and `LGDisc_v1` work remains in
the full Stage 2 program. It must not be silently implied by this minimum
bundle.

### Go gate

- preserving frames retain the preregistered ordering and decision class in
  both held-out primary and replication splits;
- destructive frames degrade or fail for the declared reason;
- line, cycle, and tree topology classes are separated by the frozen adapter;
- no-geometry is rejected and the unseen family abstains;
- primary and replication uncertainty is clustered by latent instance and
  reported separately; and
- no scale, threshold, adapter parameter, local radius, or projection setting
  is selected from primary or replication results.

### Stop condition

Stop model-entry work if any held-out control fails, ranking stability reverses,
the topology adapter needs held-out tuning, a reserved split is reopened, or a
result can pass only by pooling primary and replication. Preserve the failure
and redesign under a new version with fresh support.

## Stage 3 entry sequence

Only after a future versioned Stage 2G gate passes, implement and validate a payload-free Stage 3A
execution contract. It must bind prompt rows, templates, entities, layers,
token positions, observer frames, metrics, baselines, split roles, cluster
units, multiplicity correction, artifact locations, memory/swap stop rules,
and failure-preservation behavior before loading a model.

The execution ladder is sequential:

1. Pythia 70M is the first separately authorized one-shot model run.
2. Pythia 160M is eligible only after the 70M report is valid and its stop rules
   permit continuation.
3. Pythia 410M is eligible only after the 160M report is valid and its stop
   rules permit continuation.
4. Models at 1B and above remain unauthorized until the complete small ladder
   is adjudicated. A load-only feasibility check is not a scientific gate.

No step automatically authorizes the next one.

## UI and visualization timing

UI design should begin now. The repository already has a validated static,
metadata-only dashboard, so the design effort can use real artifact identities,
gate states, and lineage without waiting for new model data.

### Design now

Freeze the read model and low-fidelity layouts for:

- an evidence-lineage ribbon from protocol through report package;
- a gate matrix that keeps failures and missing evidence visible;
- an observer-frame comparison view with preserving and destructive controls;
- separate primary and replication interval views;
- a local-order versus topology decision panel;
- a sequential model-ladder status view;
- a failure and abstention ledger; and
- machine headroom, run state, and artifact-presence metadata.

Every visual value must map to a source artifact ID, canonical digest, evidence
class, observer frame, and claim boundary. The UI must not recompute research
metrics, select winners, hide failed gates, expose raw prompts or activations,
or convert missing evidence into a neutral success state.

### Implement before the first 70M run

The Stage 2G aggregate output schema is now frozen, and the failed calibration
lock supplies a real stopped-state fixture. Dashboard adapter implementation
can begin for the Stage 2F6 evidence package and the Stage 2G success/failure
chain. Stage 3A run-state design may continue as contract design only, but its
execution path is blocked until a future versioned Stage 2G gate passes.
Validate the experience against this failed gate, synthetic fixtures, and
blocked states before it sees new model output.

This gives the first model run an observable execution surface without making
the UI part of the scientific calculation.

### Refine after the small ladder

Use the actual aggregate 70M, 160M, and 410M report schemas to refine
comparison views. Richer interactive Atlas, Frame Explorer, and tomography
views remain behind stable versioned read models and the later Stage 7 product
proof. Decorative manifold views must not precede a validated mapping from
their marks to measurements and uncertainty.

## Expected runway

The Stage 2G calibration gate has failed, so the responsible path to the first
model run is now conditional on a new version:

1. the completed Stage 2G coverage, preregistration, generator, analysis, and guarded runner contracts;
2. the completed metric-training lock and preserved failed calibration lock;
3. a versioned failure-review and redesign contract with fresh support reservations;
4. new separately authorized metric-training, calibration, primary, and replication synthetic gates under that future contract;
5. the Stage 3A payload-free execution contract and preflight; and
6. separate authorization for the Pythia 70M one-shot.

The guarded runner, metric-training, and calibration slices are complete under
v1. Neither consumed split may be rerun. The failed calibration result blocks
the v1 held-out evaluator, primary, replication, and Stage 3A execution gates.
The 160M and 410M runs remain conditional on a future 70M pass; 1B-12B
execution is intentionally not date-promised before that readout.

The first UI wireframes and read-model design can proceed in parallel now. A
validated internal evidence-explorer increment should target completion before
the first 70M execution, while a production-like or public-facing interface
belongs after the small-model schemas and failure modes are observed.

## Validation path

This document is governance-only and must pass the repository governance,
documentation-link, placeholder, secret-marker, and no-model validation paths.
It creates no execution authorization.

## Risks and rollback

| Risk | Control | Rollback |
| --- | --- | --- |
| Minimum gate becomes a shortcut to broad claims | Keep full Stage 2 open and enumerate deferred families and metrics | Withdraw model-entry eligibility without changing preserved evidence |
| UI aesthetics imply scientific authority | Render provenance, failures, uncertainty, and claim class as primary elements | Fall back to the existing metadata-only dashboard |
| Large models are staged before the small ladder speaks | Require one authorization per model and preserve resource stop rules | Stop after the last valid small-model report |
| A held-out failure triggers tuning | Preserve the package and require a new version with fresh support | Quarantine the failed version from confirmatory claims |
