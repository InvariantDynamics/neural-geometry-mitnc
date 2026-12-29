# Stage 2G Known-Geometry Calibration Lock Review

Date: 2026-08-02

Decision: `FAIL_CALIBRATION_LOCK`

Evidence class: aggregate synthetic calibration failure; not held-out, model,
topology-recovery, or scientific evidence

## Executive conclusion

The frozen Stage 2G `CALIBRATION` split was consumed exactly once after
explicit authorization and produced a valid aggregate failure lock. The run
generated and scored all 5,184 declared calibration cases in memory against the
exact passing metric-training lock. The out-of-library abstention control passed
in every nuisance cell, but the frozen conjunctive gate failed both the
`PS_v1` separation and topology-adapter requirements.

This is a scientific stop, not a package or runtime failure. The result blocks
primary, replication, Stage 3A model entry, and every model run under this
Stage 2G version. Calibration must not be regenerated, retried, or refit under
the same contract. Any redesign requires a new version, a preregistered change
rationale, and fresh disjoint support.

## Authorization and execution boundary

The user instruction `proceed` followed an explicit operator boundary stating
that it would authorize the Stage 2G calibration one-shot only against the exact
passing metric-training lock. Primary, replication, and model inference
remained unauthorized.

Pre-execution checks confirmed:

- 62 focused runner, generator, analysis, governance, and stage tests passed;
- the exact metric-training package validated without support regeneration;
- the outside-Git calibration destination was absent;
- 1.1 TiB of disk space was available; and
- the system reported 76% free memory pressure after execution, with no swap
  events during the 14.15-second run.

The preflight also found and repaired a validator defect that would have
rejected a completed-but-failed gate package. Regression tests now preserve
both completed scientific failures and earlier operational failures while
rejecting a failure status unsupported by the aggregate gate evidence.

## Frozen inputs and implementation identity

The execution ran from base commit
`040047afc31911fddb907de8cc4bb1d3844b4e7b` on branch
`codex/stage2f6-replication-evidence-closure`, with the complete Stage 2F6 and
Stage 2G change set still uncommitted. The exact execution-time file hashes are
preserved here and must be retained in the eventual commit.

| Input | Identity |
| --- | --- |
| Stage 2G preregistration canonical SHA-256 | `5cbde3a1e731f7d66c01eae22a5b9610c554c66c19758a0fbb5d79f9b37f3826` |
| Stage 2G generator canonical SHA-256 | `0ac2f6aca4e838f70f3a598f6bed43d8ebe3b5b121f91af306db58924bfc5ea6` |
| Stage 2G analysis canonical SHA-256 | `29629b3095454976a04f5c961543375ea9f41d0db5fadccfd80a401ac4e459de` |
| Formal metric protocol canonical SHA-256 | `de241a2a32e0799ea6e9555e82d4a607a6e19d2035f7bc82bf88596c4cb5fbe1` |
| Runner source file SHA-256 | `ebca2ab05437d0bd2ea3a8635ddb6e709266bda813ab35d1c0173672cf25d85f` |
| Generator source file SHA-256 | `bbeba86330d3a9cb1762aab1fbbd97cf77a6dbfa462302318e3c7ac65e789733` |
| Analysis source file SHA-256 | `d8a59aca3354d4704b173a8065624d513f8e6ba1be2ac91035d5239c977f8fdb` |
| Preregistration validator source file SHA-256 | `afeb0f28a655c918d3252a7252cf0079b69b987eee20282bd450b8a9e62ecd7b` |
| Preregistration contract file SHA-256 | `e61880033570e824cdb0a9abaeb35b63c3994a4b6c48117291a4d4e08b1ec43e` |

## Exact upstream binding

| Artifact | Identity |
| --- | --- |
| Metric-training lock ID | `stage2g_metric_training_lock_9d9e7e159ca1da6eb140` |
| Metric-training lock canonical SHA-256 | `53066503933320e47a23f9f3ce9c33a16f81ec53c0b131296b2f7bd1ebd55914` |
| Frozen formal `PS_v1` scale | `0.999594074133` |
| Frozen `LGD_v1` local radius | `0.6653932671` |
| Frozen topology candidate count | `19` |

Metric-training support was not regenerated. The selected calibration values
came only from the frozen calibration split and the candidate set already bound
by that exact upstream lock.

## Preserved calibration package

The exact two-file aggregate package remains outside Git at:

`$NG_LAB_ROOT/reports/known-geometry-stage2g/calibration-v1`

| Artifact | Identity |
| --- | --- |
| Calibration lock ID | `stage2g_calibration_lock_d45935d44f425f630bd8` |
| Lock canonical SHA-256 | `4162c003d465bdc37d618faa13d3d0c89c8d73877a9b999e93d56b8d4afda42f` |
| `calibration_lock.json` file SHA-256 | `82b19bf6a51decde9d745f3fc464d2c3639dfdf197cfe5855a1028a4a5892c9d` |
| `report_package_manifest.json` file SHA-256 | `94e55aaac6f9419d0198f2b63e93c1d97cb997c8ce46ef72daf4543a456b6b81` |
| Calibration support digest | `5ee639f62bf03ce2c4cd2537d76dbbcae7c29a5fd8278bec2fbc0ffe529d476b` |
| Support case count | `5,184` |
| Metric-scored case count | `4,032` |
| Out-of-library abstention case count | `1,152` |
| Topology-selection case count | `1,728` |

The package validator confirmed the exact file set, manifest hashes, upstream
bindings, failure evidence, and runtime boundaries without regenerating
reserved support.

## Selected values and gate adjudication

| Quantity | Aggregate result | Required | Decision |
| --- | ---: | ---: | --- |
| Selected `PS_v1` threshold | `0.464783760318` | calibration-selected | Frozen in failure record |
| Minimum family balanced accuracy | `0.979166666667` | `1.0` by every nuisance cell | Fail |
| Global balanced accuracy | `0.98046875` | diagnostic | Recorded |
| Minimum two-sided class margin | `-0.444807331669` | `> 0.0` | Fail |
| Selected topology parameter | `0.5150678057` | from frozen candidates | Frozen in failure record |
| Minimum topology family accuracy | `0.0` | `1.0` by every nuisance cell | Fail |
| Macro topology family accuracy | `0.076388888889` | diagnostic | Recorded |
| Out-of-library abstention rate | `1.0` in all cells | `1.0` | Pass |

Family-level threshold balanced accuracies were `0.981770833333` for line,
`0.98046875` for cycle, and `0.979166666667` for tree. Family-level topology
accuracies were `0.0` for line, `0.229166666667` for cycle, and `0.0` for tree.

| Nuisance cell | Balanced accuracy | Abstention | Topology accuracy |
| --- | ---: | ---: | ---: |
| noise 0.0, missing 0 | `0.983506944444` | `1.0` | `0.222222222222` |
| noise 0.0, missing 2 | `0.983506944444` | `1.0` | `0.006944444444` |
| noise 0.0, missing 4 | `0.980902777778` | `1.0` | `0.0` |
| noise 0.0075, missing 0 | `0.980034722222` | `1.0` | `0.222222222222` |
| noise 0.0075, missing 2 | `0.980034722222` | `1.0` | `0.006944444444` |
| noise 0.0075, missing 4 | `0.977430555556` | `1.0` | `0.0` |
| noise 0.015, missing 0 | `0.980034722222` | `1.0` | `0.222222222222` |
| noise 0.015, missing 2 | `0.980034722222` | `1.0` | `0.006944444444` |
| noise 0.015, missing 4 | `0.980034722222` | `1.0` | `0.0` |
| noise 0.03, missing 0 | `0.980034722222` | `1.0` | `0.222222222222` |
| noise 0.03, missing 2 | `0.980034722222` | `1.0` | `0.006944444444` |
| noise 0.03, missing 4 | `0.980034722222` | `1.0` | `0.0` |

The negative margin establishes overlap under the selected `PS_v1` decision
rule. The topology rates establish that this frozen threshold-graph adapter did
not recover the declared topology classes under the calibration workload. The
aggregate record does not identify a unique causal mechanism, and no post hoc
retuning is permitted on this split.

## Runtime and leakage review

- Calibration support was generated once in memory.
- Metric-training support was not regenerated.
- Raw geometry and per-case payloads were not persisted.
- Primary and replication support were not read.
- No model was loaded and no model inference occurred.
- Runtime was 14.15 seconds with maximum resident set size 63,471,616 bytes.
- The exact failed package was revalidated without support recomputation.
- The calibration split must not be rerun, refit, or regenerated.

## Claim adjudication

Supported:

- The exact Stage 2G calibration workload completed and produced a valid,
  aggregate-only failed calibration lock.
- The abstention control passed across all declared nuisance cells.
- The frozen `PS_v1` decision rule and topology adapter failed their
  preregistered conjunctive calibration criteria.
- This Stage 2G version must stop before held-out or model execution.

Not supported:

- A unique root cause for either calibration failure.
- Observer-frame ranking stability, topology recovery, held-out generalization,
  or model-facing metric validity.
- Neural-activation, behavior, scale, mechanism, steering, safety, product, or
  scientific claims.
- Permission to tune on this calibration split or execute primary,
  replication, Stage 3A, Pythia 70M, or any larger model.

## Next gate

The next smallest gate is a failure review and versioned redesign contract,
without execution. It must decide whether to retire or replace the global
`PS_v1` decision rule and threshold-graph topology adapter, state the failure
hypotheses without claiming cause, reserve fresh disjoint support, and preserve
this v1 package as immutable evidence. No new synthetic or model execution is
authorized by this review.

## Safe revalidation

```sh
uv run ng-validate-known-geometry-stage2g-training-calibration-runner \
  --repo-root . \
  --metric-training-report-dir $NG_LAB_ROOT/reports/known-geometry-stage2g/metric-training-v1 \
  --calibration-report-dir $NG_LAB_ROOT/reports/known-geometry-stage2g/calibration-v1
```

Repository closure changes must also pass project-governance validation and the
complete no-model stage.
