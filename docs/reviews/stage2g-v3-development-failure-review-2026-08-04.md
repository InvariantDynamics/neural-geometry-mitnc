# Stage 2G v3 development failure review

Date: 2026-08-04
Disposition: `FAILURE_PRESERVED_SUCCESSOR_DESIGN_NOT_AUTHORIZED`
Retry disposition: `NO_RETRY`

## Executive conclusion

The authorized Stage 2G v3 development one-shot completed its intended
reference-fit, candidate-selection, check-scoring, and aggregate-persistence
path. It therefore repaired the Stage 2G v2 zero-MAD operational defect. The
result was nevertheless a valid fail-closed `FAIL_DEVELOPMENT_CHECK`, not a
software crash or a workstation failure.

The primary failure was the frozen LGD ordering gate. At observation noise
`0.03`, the collapse-to-point control stopped behaving like a maximally
destructive distance control because the generator zeroed its coordinates and
then added coordinate noise before computing distances. Its LGD score fell
below the worst seeded Gaussian projection in the line family. The exact check
margin was `-0.084105444818` after a positive selection margin of
`0.171150708544`.

The OOD check also missed its frozen limit: `0.051587301587` rather than at
most `0.05`. That is 104 recognition errors among 2,016 cases, four more than
the maximum integer count of 100. The one-sided binomial upper-tail probability
at `p = 0.05` is approximately `0.385896629915`, so this review classifies the
OOD miss as a secondary finite-sample overrun, not a confirmed structural OOD
defect. The deterministic preregistered gate still correctly fails.

This review does not authorize a v3 retry, a v4 contract, fresh support,
metric training, calibration, primary or replication access, Stage 3A, model
inference, or a scientific claim.

## Exact execution binding

| Field | Frozen value |
| --- | --- |
| Source commit | `810655e9cab8ff744b8d27a900a698b8c78100e3` |
| Execution ID | `known_geometry_stage2g_v3_development_execution_v1_c86e1749d7a24ff13523` |
| Outcome | `FAIL_DEVELOPMENT_CHECK` |
| Plan ID | `known_geometry_stage2g_v3_development_execution_plan_v1_3626a9064e849a780edc` |
| Plan canonical digest | `b23c0107bc60f3fc2a7bca54e68b4f5f5f9cab686a3b3756141b60f6a8177b19` |
| Runner-configuration digest | `84e0fda35db9055e8e6526674e41dec9948a5be3a77f43741794d0c1a440f517` |
| Summary canonical digest | `457214b94508d4ec100a448727940f3913ec7f24188df3405d40e05888385afd` |
| Serialized summary SHA-256 | `1f797f511193d71baf1203c4c3bf6fe426c2c5ed2fdf973b4494f152dd784c08` |
| Manifest SHA-256 | `aadb9774caa22abfc4f840b62c8ea0da584c34edfb17edb9cfe36e1ea18593ce` |

The package remained aggregate-only. It persisted no raw payloads and no
per-case rows. The frozen support digests were:

- reference fit: `24fe3ceb33ce3d163f32c451bafde565de3ddd9df398701d3dde42d85fa6df9f`
- candidate selection: `35195c2086fc0f00e6c3627624c510f9ca28baa98d8a9f6245e7f824378a7363`
- development check: `ca5498a1df62a8f075f103217590668699e9f69aa9d399d7d6c3449325ade12d`

## What worked

The v3 one-shot produced all of the evidence needed to distinguish an
operational failure from a gate failure:

- all 4,224 planned development cases executed;
- the nine-feature positive-MAD OOD reference fit completed;
- candidate tolerance `0.02` was selected without opening later roles;
- provisional PS scale `0.999326673515` and LGD radius `0.664580774275`
  remained development-only and nonportable;
- check topology-class accuracy was `1.0`;
- preserving-frame edge fidelity was `1.0`;
- degree-preserving-rewire edge fidelity was `0.5`, below the exclusion limit;
- partial-observation topology abstention was `1.0`;
- PS and PSE check margins were both positive at `0.022143172444`;
- no calibration, primary, replication, or model payload was read.

This rules out recurrence of the v2 zero-MAD defect and rules out the selected
topology tolerance as the source of this failure.

## Primary failure: high-noise LGD control inversion

The frozen distance gate computes, inside each matched family, cluster, noise,
and missingness stratum, the minimum control score minus the maximum
preserving-candidate score. Every matched margin must be strictly positive.

The persisted family/frame/noise/missingness envelopes show the crossover:

| Family | Noise | Minimum control LGD | Maximum preserving LGD | Aggregate envelope | Frames |
| --- | ---: | ---: | ---: | ---: | --- |
| line | 0.015 | 0.854687331673 | 0.809773103178 | +0.044914228495 | collapse vs Gaussian projection |
| line | 0.03 | 0.709374663443 | 0.831076460298 | -0.121701796855 | collapse vs Gaussian projection |
| tree | 0.03 | 0.772243277635 | 0.846012526395 | -0.073769248760 | collapse vs Gaussian projection |

The recorded matched minimum of `-0.084105444818` must come from the line
family at noise `0.03`: the tree aggregate lower bound cannot reach that value,
while the line aggregate interval contains it. Because aggregates pool the
eight check clusters and no per-case rows were persisted, this review cannot
identify the exact cluster or missingness stratum without consuming fresh
support. It does not do so.

The source mechanism is direct. For `collapse_to_point`, the v2 generator
inherited by v3 creates zero coordinates, applies observation noise to those
coordinates, and then computes Euclidean distances. At nonzero noise the
nominally collapsed control becomes a small random point cloud. As noise rises,
its LGD score moves toward preserving behavior. The seeded Gaussian projection
also degrades somewhat, but the dominant crossover is the collapse control
improving under noise.

This is a control-semantics and nuisance-interaction problem under the frozen
LGD gate. It is not evidence that LGD is scientifically invalid, and it does
not itself prescribe the successor design.

## Secondary failure: OOD finite-sample overrun

The check recognition population had 104 errors among 2,016 cases. The frozen
`<= 0.05` rule permits at most 100 errors, so the deterministic miss is real.
However, the one-sided binomial upper-tail probability at a true rate of 0.05
is about 0.386, and a Wilson 95% interval is approximately
`[0.042756, 0.062124]`. The aggregate evidence therefore does not establish a
systematic OOD degradation.

Out-of-library coverage was 93 of 96, or `0.96875`, with three misses. The v3
contract had no separate minimum coverage threshold, so coverage is descriptive
and cannot be promoted into a retroactive pass or failure rule.

## What is ruled out and what remains unknown

Ruled out by the persisted aggregate evidence and source inspection:

- a repeated zero-MAD reference-fit failure;
- a model-loading, memory-pressure, cable, or workstation failure;
- a topology-tolerance selection failure;
- a PS or PSE ordering failure;
- accidental access to metric-training, calibration, primary, replication, or
  model roles.

Not established:

- the exact cluster and missingness cell producing the recorded LGD minimum;
- whether a differently defined collapse control is the correct successor;
- whether LGD gate semantics should change rather than the control generator;
- whether the OOD overrun would recur on fresh support;
- any model-facing or scientific conclusion.

## Decision boundary and next gate

The consumed `V3_SUCCESSOR_DEVELOPMENT` role is closed and may not be retried.
The exact failed package remains the authoritative development result. The next
possible slice is a separate, payload-free decision about whether to design a
versioned successor contract. Such a decision would need to freeze control
semantics under nuisance, LGD gate intent, fresh disjoint seed namespaces, and
OOD adjudication before any support access.

That successor-design decision is outside this review. Current authority stops
here: `NO_RETRY`, no v4 contract, no v4 execution, no later roles, and no model.
