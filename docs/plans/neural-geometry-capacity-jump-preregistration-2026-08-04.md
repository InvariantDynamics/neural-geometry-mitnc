# Neural Geometry Capacity-Jump Preregistration

## Goal

Test the possibility that the prior search asked a relatively small model to
produce a geometric structure that requires a more complex representational
substrate. The primary contrast is intentionally discontinuous: Pythia 410M
versus Pythia 12B.

## Boundary

This slice freezes a payload-free exploratory experiment contract. It does not
load a model, read a model cache, generate activations, compute a metric, reopen
Stage 2G, or authorize an execution. The failed Stage 2G v3 role remains closed
with `NO_RETRY`; its review is hash-bound only to preserve that separation.

Evidence class:
`PREEXECUTION_EXPLORATORY_CAPACITY_HYPOTHESIS_PREREGISTRATION`.

## Why this contrast is useful

Pythia supplies a controlled family spanning 70M through 12B with models
trained on the same data in the same order, making scale less confounded than a
cross-family comparison. That does not make model size the only changing
variable, but it makes a 410M-to-12B jump a clean first test of the proposed
substrate-complexity threshold. See the
[Pythia paper](https://proceedings.mlr.press/v202/biderman23a.html).

The preregistration keeps four explanations distinct:

1. **Capacity threshold:** candidate density or continuous strength increases
   at 12B and replicates across prompt families.
2. **Opportunity surface:** absolute count increases but count per standardized
   model-layer-family search cell and strength remain stable.
3. **Resolution threshold:** continuous margins improve but do not cross the
   later frozen pocket-candidate rule.
4. **Metric artifact:** a binary label jumps while continuous endpoints remain
   smooth or weak.

This distinction matters because apparent emergence can be created by metric
choice even when the underlying quantity changes continuously; see
[Schaeffer et al.](https://arxiv.org/abs/2304.15004).

## Frozen primary contrast

| Dimension | Pythia 410M | Pythia 12B |
|---|---:|---:|
| Snapshot | `c4fc8d586d62df497f1f9b69d66d3ca419992d3e` | `39c1bd94f9dbe4ebd1d191f364cb33a2e5c47707` |
| Hidden-state depth | 24 | 36 |
| Matched depth fractions | 0.5, 1.0 | 0.5, 1.0 |
| Exact layers | 12, 24 | 18, 36 |
| Token observer | final token | final token |

Five existing positive/control prompt families are frozen: grouped letters,
clock hours, compass octants, chromatic notes, and modulo-10 residues. Every
positive fixture stays paired with its shuffled-label control. There are 20
standardized cells per model and 40 total cells; adaptive prompt search,
adaptive layer search, and best-layer reporting are forbidden.

## Measurement and interpretation

The primary readout remains continuous. The required downstream analysis spec
must freeze the exact cell statistic and numeric gates before any model load.
It must report positive-minus-control distance-rank margin,
control-minus-positive Projection Shadow Error margin, and cross-template
persistence margin, plus absolute candidate count and candidate density per
standardized search cell.

Multiplicity is frozen as paired sign-flip max-statistic family-wise control at
alpha 0.05 over all declared cells, using 10,000 resamples and seed 62041.
Effect sizes and intervals remain reportable when the gate fails. A single
layer or single prompt-family signal is a local candidate, not replication.
Causal or mechanistic interpretation is excluded.

## Resource stops

Only one model may be resident at a time. Before load, available memory must be
at least 1.35 times declared model-weight bytes plus 8 GiB. During execution,
available memory may not fall below 8 GiB and swap may not increase from its
preload baseline. Either event aborts the run and preserves a failure receipt.
After release, available memory must recover to at least 90 percent of the
preload value and no model process may remain. Automatic retry is forbidden.

These are experiment controls, not current authorization to exercise them.

## Validation

```sh
uv run pytest tests/test_capacity_jump_preregistration.py tests/test_project_governance.py tests/test_validate_stage.py -q
uv run ng-validate-capacity-jump-preregistration \
  --repo-root . \
  --spec protocols/measurement_contracts/neural_geometry_capacity_jump_preregistration_v1.json \
  --model-registry protocols/models/small_causal_lms_v0.json \
  --failure-review docs/reviews/stage2g-v3-development-failure-review-2026-08-04.md
uv run python scripts/validate_stage.py capacity-jump-preregistration
```

The payload-free capacity-jump analysis-and-runner contract is now implemented
in [`neural-geometry-capacity-jump-analysis-runner-contract-2026-08-04.md`](neural-geometry-capacity-jump-analysis-runner-contract-2026-08-04.md).
Model execution remains blocked behind guarded runner implementation, synthetic
conformance, and separate explicit authorization.
