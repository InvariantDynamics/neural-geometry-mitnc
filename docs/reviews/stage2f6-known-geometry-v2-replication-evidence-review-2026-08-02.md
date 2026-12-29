# Stage 2F6 Known-Geometry v2 Replication Evidence Review

Date: 2026-08-02

Decision: `PASS_REPLICATION_GATE`

Evidence class: independent synthetic known-geometry v2 replication

## Executive conclusion

The frozen Stage 2F6 replication split was consumed exactly once and passed
the preregistered gate. All 1,152 replication cases matched their expected
decisions across all 12 declared nuisance cells. The minimum two-sided class
margin remained positive at `0.087597704689`, including the highest-noise,
four-missing-point cell. The separately reported 10,000-resample clustered
bootstrap intervals were `[1.0, 1.0]` for preserve recall, reject recall,
balanced accuracy, and out-of-library abstention.

This result closes the Stage 2F v2 line/cycle `PS_v1` pilot through independent
synthetic replication. It does not close the broader Stage 2 validation plan,
which still names expanded known-geometry families, multiple metric families,
and observer-frame perturbation stability. It is not model-facing evidence and
does not authorize Stage 3 execution, model scale-up, topology, mechanism,
behavior, steering, or scientific claims.

## Question reviewed

Did the unchanged v2 metric procedure and frozen calibration parameters retain
the preregistered preserving, destructive, no-geometry, and out-of-library
decisions on an independent synthetic replication split without refitting,
pooling, retrying, or persisting raw/per-case payloads?

## Frozen inputs

| Input | Bound identity |
| --- | --- |
| Repository merge commit | `040047afc31911fddb907de8cc4bb1d3844b4e7b` |
| Preregistration canonical SHA-256 | `e69f4ca16f1541d32b1a24920942441ce969796a3eb7f9864ebb78baf8fc5663` |
| Calibration lock ID | `known_geometry_v2_calibration_lock_v1_77da9673f1d7a83604ee` |
| Calibration canonical SHA-256 | `b855cee24abeb1ab9606a67f370c874dccae26549f4161658a32609756951812` |
| Frozen `PS_v1` scale | `0.999439816703` |
| Frozen `PS_v1` threshold | `0.782257923852` |
| Primary evaluation ID | `known_geometry_v2_primary_evaluation_v1_93f8543eb2daa469fb25` |
| Primary canonical SHA-256 | `3df29a4b303b17dd0d66f1d8a68b5f62b07eb00bf41aaeec71d48676a93e0a77` |
| Primary support digest | `89b0fb8a0f7f36c650cb1980289fd1bce5e10c118e0b8b6f7e86d0a90b2ae748` |

The calibration and primary packages were revalidated immediately before the
one-shot command. The replication evaluator reported no primary payload
recomputation or primary/replication pooling.

## Preserved replication package

The aggregate-only package remains outside Git at:

`$NG_LAB_ROOT/reports/stage2f6-known-geometry-v2-replication-20260802.2yFXit`

| Artifact | Identity |
| --- | --- |
| Replication evaluation ID | `known_geometry_v2_replication_evaluation_v1_9ca4a74090adabd8014b` |
| Replication canonical SHA-256 | `5b5e66df4a8d90dedb35dc4aaecb93c26a4992f748a6aeaabbf3d2e20628eef1` |
| Replication support digest | `a1f952a3c21618b36982a4abaef2793b6a66a1da83cd05c419d5d3f9ec680ba4` |
| `replication_summary.json` SHA-256 | `4e71e66b9e2a1547783183cade5c6c76a9b302a166337f2d9100a0ba7d7892fa` |
| `report_package_manifest.json` SHA-256 | `d4000f2645bcde01dd1a1a423d149568a4798848ad609112bea7b89e905e0db8` |

The package contains exactly those two JSON files. Raw geometry, per-case
metrics, bootstrap draws, and model outputs were not persisted.

## Gate readout

| Measure | Result |
| --- | ---: |
| Executed cases | 1,152 |
| Pair observations | 106,368 |
| Nuisance cells | 12 |
| Exact expected decisions | 1,152 / 1,152 |
| Minimum two-sided class margin | `0.087597704689` |
| Preserve recall | `1.0` |
| Reject recall | `1.0` |
| Balanced accuracy | `1.0` |
| Out-of-library abstention rate | `1.0` |
| Bootstrap resamples | 10,000 |
| 95% interval for all four endpoints | `[1.0, 1.0]` |

Every nuisance cell passed. The smallest margin occurred at observation-noise
amplitude `0.03` with four missing points. That cell still matched all 96
expected decisions.

## Primary and replication separation

The primary and replication summaries remain separate and must not be pooled.
For context only, the primary minimum margin was `0.083186905060`; the
replication minimum margin was `0.087597704689`. Both splits matched every
expected decision, but neither interval nor support digest was combined.

The replication used its frozen seed namespaces, bootstrap seed `92033`, and
16 latent clusters per family. The primary used its distinct frozen namespaces
and bootstrap seed `92031`.

## Controls and leakage review

- Calibration parameters were unchanged.
- The primary evaluation was not reauthorized or recomputed.
- Primary and replication records were not pooled.
- Matched preserving and destructive conditions stayed with each latent
  cluster during resampling.
- No-geometry cases were rejected as declared.
- Out-of-library cases abstained as declared.
- Raw payload and per-case metric persistence remained false.
- The command executed once; retry under the same preregistration is forbidden.
- No model inference occurred.

## Claim adjudication

Supported:

- The frozen v2 `PS_v1` decision procedure passed its independent synthetic
  line/cycle replication gate under the declared noise and missingness grid.
- The aggregate package preserves exact calibration, primary, replication,
  uncertainty, and implementation lineage.
- The pilot provides positive synthetic evidence that the selected threshold
  was not specific to the primary seed namespace.

Not supported:

- Full Stage 2 known-geometry validation across the broader family and metric
  universe in the program plan.
- Metric validity on neural activations or behavior distributions.
- Topology recovery, causal mechanism, H1/H2, scaling, allometry, product,
  steering, safety, or scientific claims.
- Permission to rerun any consumed Stage 2F2, 2F4, 2F5, or 2F6 split.

## Governance decision

Mark the Stage 2F6 evaluator entry `implemented`, `validated`, `executed`, and
`gated`. Keep the broader Stage 2 measurement-validation entry open because
its expanded-family, multi-metric, and observer-perturbation requirements have
not been executed. Keep Stage 3 planned and unauthorized.

The next smallest defensible slice is a contract-only Stage 2 coverage-gap
adjudication: explicitly decide which remaining family, metric, and
observer-perturbation requirements are necessary before any model-facing
benchmark can be authorized.

## Validation path

The preserved package is safe to revalidate without recomputing primary or
replication payloads:

```sh
uv run ng-validate-known-geometry-v2-replication-evaluator \
  --repo-root . \
  --calibration-package-dir /outside-git/stage2f4-calibration \
  --primary-package-dir /outside-git/stage2f5-primary \
  --report-dir /outside-git/stage2f6-replication
```

Repository closure changes must also pass project-governance validation and
the complete no-model stage.
