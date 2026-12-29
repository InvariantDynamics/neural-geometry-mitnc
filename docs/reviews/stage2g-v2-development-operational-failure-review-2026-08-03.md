# Stage 2G v2 Development Operational Failure Review

Date: 2026-08-03

Decision: `SUCCESSOR_CONTRACT_REQUIRED_NO_EXECUTION_AUTHORIZED`

Disposition: `NO_RETRY`

Evidence class: exact aggregate-package review, static implementation review,
and deterministic nonreserved sentinel diagnosis; not new development,
calibration, held-out, model, or scientific evidence

## Executive conclusion

The authorized Stage 2G v2 development attempt ended as a valid preserved
`FAIL_OPERATIONAL` package with failure class `ValueError`. It did not admit a
candidate, provisional parameter, support digest, check result, or scientific
claim. The attempt is consumed and must not be rerun under the same contract.

The historical package records the exception class but not its stage or
message, so it cannot prove which `ValueError` was raised first. A complete
nonreserved diagnostic over all 12 nuisance cells and all six frozen topology
tolerances nevertheless finds an unavoidable defect in the current OOD path:
`distance_q50` and `triangle_slack_q10` have zero median absolute deviation for
every candidate. Candidate `0.0`, which the runner evaluates first, also has
zero MAD for `graph_edge_density` and `graph_max_degree_fraction`.

The frozen analysis contract requires featurewise positive MAD and fail-closed
rejection of any zero scale. Therefore the current runner cannot complete OOD
reference fitting even if every earlier generation and scoring step succeeds.
This is an operational contract/implementation incompatibility, not evidence
against the neural-geometry hypothesis and not a workstation, Thunderbolt, or
model failure.

The next eligible artifact is a versioned payload-free successor contract. It
must freeze corrected OOD feature semantics, fresh disjoint support, and an
end-to-end nonreserved gate before any new execution can be considered.

## Review boundary

This review used only:

- the exact two-file failed execution package and exact two-file plan package;
- aggregate identifiers and hashes from those packages;
- source at merged commit
  `c49bfc65dfee5449982a8a63016ed0d1acd274dc`;
- static code and test inspection; and
- deterministic sentinel generation with explicit nonreserved seeds at or
  above `900000`.

This review did not:

- regenerate or reopen the consumed `V2_REDESIGN_DEVELOPMENT` role;
- read or persist raw or per-case development records;
- access check, calibration, primary, or replication support;
- select a replacement OOD feature set or numerical floor;
- authorize a successor role or execution; or
- load or execute a model.

## Exact failure binding

| Field | Preserved value |
| --- | --- |
| Execution ID | `known_geometry_stage2g_v2_development_execution_v1_d3dcb2ca29051b61d52e` |
| Outcome | `FAIL_OPERATIONAL` |
| Failure class | `ValueError` |
| Plan canonical SHA-256 | `5aabfd4d036ee245523acec35370d8629abec799777c5b3d4531835406e033e7` |
| Runner configuration SHA-256 | `b0a68a37d8b126c9ec818ba7cab02b91ef5e392e311e92b8dcafd0288f5b18e6` |
| Summary canonical SHA-256 | `8deba9d6cc9477c3fa4f631f7d0529be885e9c3702912450951c9b98101eb8f1` |
| Summary file SHA-256 | `c5b6b88d0acaee94559813bf0cd918e0d3f7a45e78b237215b2efd044676c362` |
| Manifest file SHA-256 | `573c9b87744bc6451a4c82eec6052f51ebf741011295ba0959fc6d46b2aa8467` |

The package validates without recomputing reserved support. It records:

- no candidate summaries;
- no selected topology tolerance;
- no provisional `PS_v1` scale or `LGD_v1` radius;
- no admitted reference-fit or candidate-selection support digest;
- `check_support_read = false`;
- no calibration, primary, replication, or model access;
- no raw payload persistence; and
- no per-case result persistence.

The absence of admitted support digests does not establish exactly how far the
in-memory process advanced before failing. That stage was not recorded in the
historical schema.

## Finding F1: the failure package is valid but under-instrumented

Status: `CONFIRMED_FROM_EXACT_PACKAGE_AND_SOURCE`

The package correctly preserves an operational failure and prevents a retry.
Its failure record contains only `failure_code = ValueError`. It does not
contain a sanitized execution stage or reason code. Multiple generator,
distance-support, parameter-fit, and OOD-fit paths can raise `ValueError`, so
the package alone cannot identify the observed raise site.

The runner now defines bounded stage labels for future operational failures:

- runner preflight;
- reference-fit support generation;
- candidate-selection support generation;
- provisional distance-parameter fit;
- candidate scoring and OOD-reference fit;
- candidate selection;
- selected-candidate reference rebuild;
- check-support generation; and
- check scoring and aggregation.

Only a stage label and exception class may be persisted. Exception messages,
raw frames, seeds, per-case rows, and feature vectors remain forbidden. The
historical package remains valid without a stage field.

## Finding F2: the current OOD feature contract has unavoidable zero scales

Status: `CONFIRMED_NONRESERVED_DETERMINISTIC_REPRODUCTION_NOT_HISTORICAL_TRACE`

The diagnostic covers 252 nonreserved bundles per candidate:

- four noise amplitudes;
- three missing-point counts;
- three recognition families;
- six declared frame transforms plus the no-geometry control; and
- all six frozen topology-tolerance candidates.

That is 1,512 aggregate feature-vector evaluations. No generated frame or
per-case row is persisted.

| Topology tolerance | Zero-MAD observer features |
| ---: | --- |
| `0.0` | `distance_q50`, `graph_edge_density`, `graph_max_degree_fraction`, `triangle_slack_q10` |
| `0.005` | `distance_q50`, `triangle_slack_q10` |
| `0.01` | `distance_q50`, `triangle_slack_q10` |
| `0.02` | `distance_q50`, `triangle_slack_q10` |
| `0.03` | `distance_q50`, `triangle_slack_q10` |
| `0.04` | `distance_q50`, `triangle_slack_q10` |

The mechanism for `distance_q50` is structural. The observer feature divides
each positive-distance quantile by the same case median. For any case with
positive distance support, the normalized median is therefore exactly `1.0`.
Most reference rows have positive support, so the population median is `1.0`
and the median absolute deviation is `0.0`.

The OOD fitter in
[`known_geometry_stage2g_v2_development_runner.py`](../../src/neural_geometry/known_geometry_stage2g_v2_development_runner.py)
raises when any feature MAD is non-positive. Features are processed in sorted
order, making `distance_q50` the first unavoidable degenerate feature in the
first candidate's OOD fit after `distance_q10` and `distance_q25`.

This establishes that the current path cannot pass. Because the historical
package omitted its stage and message, it remains an inference rather than a
historical trace claim that this was the first observed exception.

## Finding F3: pre-execution tests did not exercise the failing population path

Status: `CONFIRMED_FROM_TEST_SURFACE`

The pre-execution suite verified:

- individual sentinel feature vectors were finite;
- observer features excluded family truth;
- the authorization guard fired before reserved generation;
- candidate tie-breaking followed the frozen objective;
- failure packages rejected raw leaks; and
- a mocked operational exception produced a valid exact package.

It did not execute an authorized success-path analogue using a full
nonreserved reference population. It therefore never tested whether every OOD
feature had positive MAD before the one-shot authorization. Individual
finiteness is insufficient for a population-scale robust-normalization gate.

## Ruled out by current evidence

- invalid plan or runner preflight;
- incomplete or malformed failure packaging;
- check-support access;
- calibration, primary, or replication access;
- model loading or inference;
- raw or per-case persistence;
- memory exhaustion as the reported failure class; and
- authority to retry the consumed role.

## Not established

- the exact first historical raise site;
- whether an earlier reserved-seed generation path would also have failed;
- which eligible successor OOD features are scientifically sufficient;
- whether zero-MAD features should be excluded, replaced, or transformed;
- a replacement numerical scale floor;
- any development, topology, OOD, calibration, held-out, model, mechanism, or
  safety result.

## Successor contract requirements

Before any fresh support can be accessed, a new versioned contract must:

1. quarantine the consumed v2 development role and preserve its exact failure;
2. bind this review and the exact failed package hashes;
3. freeze a successor OOD feature set before fresh support access;
4. exclude structurally degenerate features or preregister a justified
   non-data-dependent zero-scale semantic;
5. require positive MAD for every eligible feature across the full
   nonreserved nuisance and candidate grid;
6. add a full nonreserved reference-to-OOD end-to-end test;
7. retain sanitized stage-level operational failure preservation;
8. reserve fresh disjoint successor seed namespaces;
9. preserve aggregate-only, outside-Git, no-pooling, and no-retry rules; and
10. authorize no execution, held-out access, or model inference.

The successor cannot silently drop features after observing fresh support or
add an arbitrary epsilon solely to convert this failure into a pass. Any
exclusion or scale rule must be frozen from nonreserved design evidence.

## Next gate

The next eligible slice is a payload-free successor redesign contract and
validator. It may freeze corrected OOD feature semantics and fresh seed
reservations, but it must generate no reserved support and grant no execution
authority.
