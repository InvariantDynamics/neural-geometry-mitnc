# Stage 2G Known-Geometry Calibration Failure Review

Date: 2026-08-02

Decision: `REDESIGN_REQUIRED_NO_EXECUTION_AUTHORIZED`

Evidence class: post-failure static contract and aggregate-evidence review; not
new measurement, held-out evidence, model evidence, or scientific validation

## Executive conclusion

The Stage 2G calibration failure is valid and should not be retried. Static
review of the immutable aggregate lock, frozen contracts, generator, and runner
finds three separate design problems:

1. the calibration `PS_v1` values are not strictly separable by the frozen one-global-threshold rule;
2. the distance-only topology target is not reliably identifiable by the frozen one-global-absolute-threshold adapter across the declared family scales and missing-point cells; and
3. the passing abstention result measures deterministic known-family routing, not observer-derived out-of-library detection.

The first finding is established by the negative calibration margin. The
second and third are established contract mechanics whose consequences match
the aggregate failure pattern. The aggregate-only package cannot localize the
misclassified `PS_v1` cases by transform, so any finer causal attribution
remains a hypothesis.

Stage 2G v1 primary and replication are canceled and must remain unread. The
current `PS_v1` rule and topology adapter may be retained only as negative
baselines. The next eligible artifact is a machine-readable Stage 2G v2
redesign contract with fresh support reservations and no execution.

## Review boundary

This review used only:

- the exact failed calibration lock and its manifest;
- the exact passing metric-training lock binding embedded in that failure;
- the committed preregistration, generator, analysis, runner, tests, and receipts at commit `fbdb2bfdb8b02c19a96ad05fa7c8acea6ad94691`; and
- static mathematical consequences of the declared fixture and adapter construction.

This review did not:

- regenerate metric-training or calibration support;
- read raw or per-case calibration records;
- inspect primary or replication support;
- select a replacement parameter or adapter;
- run a new diagnostic experiment; or
- load or execute a model.

The source package is documented in the
[calibration lock receipt](stage2g-known-geometry-calibration-lock-review-2026-08-02.md).
Its exact calibration lock ID is
`stage2g_calibration_lock_d45935d44f425f630bd8`, with canonical SHA-256
`4162c003d465bdc37d618faa13d3d0c89c8d73877a9b999e93d56b8d4afda42f`.

## Integrity adjudication

The failure is not explained by an operational or packaging defect:

- all 5,184 calibration cases completed;
- the exact two-file package validates against the passing metric-training lock;
- the lock records `calibration_gate_not_satisfied`, not a runtime exception;
- primary and replication reads are false;
- model inference and raw/per-case persistence are false;
- the validator independently recomputes the failed gate from aggregate evidence; and
- the consumed calibration split is marked non-retryable.

The pre-execution validator repair affected only whether a legitimate failed
gate could be durably preserved. It did not change the generator, metrics,
parameter-selection objective, selected values, or gate criteria.

## Finding F1: the global `PS_v1` rule is not calibration-separable

Status: `CONFIRMED_FROM_AGGREGATE_EVIDENCE`

The frozen selector in
[`known_geometry_stage2g_training_calibration_runner.py`](../../src/neural_geometry/known_geometry_stage2g_training_calibration_runner.py)
optimizes minimum family balanced accuracy, then global balanced accuracy, then
two-sided margin, over one threshold shared by every recognition family,
observer frame, and nuisance cell. The selected threshold was
`0.464783760318`.

The result was close in classification rate but failed structurally:

| Aggregate | Result | Frozen requirement |
| --- | ---: | ---: |
| Minimum family balanced accuracy | `0.979166666667` | all nuisance cells exactly `1.0` |
| Global balanced accuracy | `0.98046875` | diagnostic |
| Minimum two-sided margin | `-0.444807331669` | strictly greater than `0.0` |
| Minimum nuisance-cell balanced accuracy | `0.977430555556` | `1.0` |

A negative two-sided margin means the observed preserving and rejecting score
supports overlap under the declared orientation. No alternative threshold on
this consumed calibration support can create strict separation without
changing the measured population, metric representation, or decision model.
Choosing a more favorable post hoc threshold would therefore be tuning on the
failed gate, not repair.

What is not known from the aggregate package is which preserving or destructive
frame types produce the overlap. The following remain hypotheses:

- `H-PS-1`: degree-preserving or unconstrained rewiring retains enough global
  distance structure to score like a preserving frame;
- `H-PS-2`: random projection, missingness, or noise depresses some preserving
  cases into the rejecting support; and
- `H-PS-3`: pooling all families and frames behind one unconditioned threshold
  is too coarse for the intended measured object.

The nearly flat cell accuracies across noise levels make a pure
noise-amplitude explanation less likely, while the lowest cell at four missing
points suggests missingness may contribute. Neither inference identifies a
case-level cause.

## Finding F2: the topology target and adapter are structurally mismatched

Status: `CONFIRMED_CONTRACT_MECHANISM_WITH_MATCHING_AGGREGATE_PATTERN`

The topology adapter receives only present-point observer distances and must
recover exact path, cycle, or non-path-tree signatures with one global absolute
distance cutoff. The generator's `observer_graph_edges` are audit metadata and
are intentionally unavailable to classification. These rules are frozen in
the
[analysis specification](../../protocols/measurement_contracts/known_geometry_stage2g_premeasurement_analysis_spec_v1.json)
and implemented by `_threshold_graph_classification`.

Three contract mechanics prevent the current rule from being a defensible
general topology adapter:

### F2.1 Family edge scales are incompatible with one absolute cutoff

The nominal 16-point line spacing is approximately `2 / 15 = 0.133`, while the
nominal cycle-neighbor chord is approximately `2 sin(pi / 16) = 0.390`. The
tree layout includes parent-child distances around one unit or more while
same-depth non-edge vertices can be only `0.25` apart. A cutoff that connects
tree parent-child edges therefore admits shorter non-edges, while a cutoff
suitable for the line does not connect the cycle or tree.

This is not merely a poor selected value. It is a lack of scale invariance in
the adapter contract. The best frozen candidate consequently achieved family
topology accuracies of `0.0` for line, `0.229166666667` for cycle, and `0.0`
for tree.

### F2.2 The declared tree edges are not guaranteed to be distance-identifiable

The tree fixture assigns hierarchical parent-child edges, but observer
distances are Euclidean distances between the plotted layered coordinates.
The contract does not guarantee an edge/non-edge distance gap or an additive
tree metric. Therefore the expected tree adjacency is not guaranteed to be a
function of the distance matrix exposed to the adapter.

An adapter cannot be held to exact latent-edge recovery when its permitted
input does not identify those edges. A future version must either change the
measured target, construct an identifiable tree metric, or explicitly admit a
different observer representation.

### F2.3 Missingness changes the observed graph but not the expected class

The classifier removes missing vertices, requires the remaining threshold graph
to be connected, and still compares it with the full latent path/cycle/tree
class. The contract does not define induced-subgraph truth, bridge inference,
or partial-topology equivalence. Removing vertices from a path, cycle, or tree
can disconnect it or change its exact signature even when the observer is
otherwise correct.

The aggregate pattern is consistent with this mechanical mismatch:

| Missing points | Topology accuracy across noise cells |
| ---: | ---: |
| `0` | `0.222222222222` |
| `2` | `0.006944444444` |
| `4` | `0.0` |

Noise amplitude has essentially no effect on these three levels; missingness
dominates the observed topology pattern. This does not prove that missingness
is the only failure mechanism, because the zero-missing gate already fails.

## Finding F3: abstention is routing conformance, not OOD detection

Status: `CONFIRMED_CONTRACT_MECHANISM_NOT_CAUSAL_TO_FAILED_GATE`

The generator assigns `pre_metric_decision = ABSTAIN` directly when
`family_id` equals the declared grid family. The runner then reports the rate
at which that pre-metric decision equals `ABSTAIN`. No observer-derived
classifier decides whether an unknown family lies outside the recognition
library.

The observed `1.0` rate in every nuisance cell is therefore valid evidence that
the deterministic family router followed its contract. It is not evidence of
out-of-library detection, open-set recognition, calibrated uncertainty, or
model-facing abstention. This did not cause the calibration failure, but it
must be corrected before an abstention claim is carried into model entry.

## Ruled out by current evidence

- metric-training regeneration during calibration;
- primary or replication access;
- model execution;
- raw or per-case artifact persistence;
- a missing calibration cell;
- an invalid or incomplete package;
- an execution exception masquerading as a scientific failure; and
- authority to retry, refit, or pool evidence.

## Not established

- which individual frame, family, or control cases crossed the `PS_v1` threshold;
- whether a family-conditioned or frame-conditioned `PS_v1` decision is scientifically desirable;
- whether any continuous absolute topology cutoff outside the 19 candidates improves one family;
- whether a scale-normalized, ordinal, graph-geodesic, or learned adapter will pass fresh support;
- whether the random projection is a primary contributor to either failure; or
- any held-out, model-facing, topology-recovery, mechanism, steering, or safety claim.

## v2 design decisions

| Surface | v1 disposition | v2 requirement |
| --- | --- | --- |
| One-global-threshold `PS_v1` rule | Retain only as a negative baseline | Development-only comparison must establish positive margin before calibration |
| Absolute threshold-graph topology adapter | Retire from confirmatory eligibility | Replace with a scale-aware adapter over an identifiable topology target |
| Current tree fixture | Retain as negative design evidence | Guarantee that the declared target is identifiable from the allowed observer input |
| Missing-point topology gate | Retire as written | Define induced-subgraph, partial-reconstruction, or abstention semantics before execution |
| Family-ID abstention | Reclassify as router conformance | Use observer-computable open-set logic or make no OOD claim |
| Stage 2G v1 primary and replication | Cancel; keep unread | Reserve fresh namespaces only under a new validated contract |
| Model entry | Blocked | Requires a complete new synthetic gate and later Stage 3A preflight |

The v2 topology decision must separate the measured objects. Distance
preservation may continue to use a distance-based metric, while topology
recovery must use a representation in which the target is actually
identifiable. Candidate families for a future development-only comparison may
include:

- a scale-normalized ordinal or mutual-neighbor graph;
- an additive graph-geodesic/tree metric with a preregistered reconstruction rule;
- an induced-subgraph endpoint with explicit missingness semantics; and
- the current absolute threshold graph as a required negative baseline.

These are design candidates, not approved methods. An oracle using hidden
`observer_graph_edges` may be included only as an audit ceiling and can never
be an eligible observer.

## Required v2 contract properties

The next contract must:

1. bind the exact v1 preregistration, metric-training lock, failed calibration lock, and this review;
2. forbid every v1 metric value and selected parameter from v2 selection except immutable postmortem metadata;
3. reserve fresh, disjoint development, calibration, primary, and replication namespaces without generating support;
4. define separate measured objects and decision rules for distance preservation, local geometry, topology, and abstention;
5. prove target identifiability from the allowed observer input before scoring accuracy;
6. preregister missingness semantics, baselines, controls, candidate-selection objectives, tie-breaks, and stop rules;
7. add aggregate family-by-frame-by-cell diagnostics sufficient to localize future failures without persisting per-case payloads;
8. retain strict no-pooling, failure-preservation, outside-Git, and no-retry rules; and
9. authorize no development execution, held-out access, or model inference.

The gate must not be rescued by lowering the existing success criterion after
seeing this failure. Any new tolerance must have an independent measurement
rationale and be frozen before fresh development support is read.

## Stop conditions for v2 design

Stop the v2 path before any execution if:

- the declared topology cannot be reconstructed from observer-visible inputs;
- an eligible adapter requires family labels, latent truth, or audit graph edges at decision time;
- missingness semantics allow silent complete-case deletion or undefined class changes;
- the development plan reuses any v1 support or parameter as selection input;
- the abstention claim still depends on the known generating family ID; or
- the contract weakens a gate solely to convert this failure into a pass.

## Next gate

Implement and validate the machine-readable
`known_geometry_stage2g_v2_redesign_spec_v1` contract without generating fresh
support or selecting numeric parameters. That contract is the only eligible
next research artifact. This review grants no execution authority.
