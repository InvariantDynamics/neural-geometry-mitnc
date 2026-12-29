# Neural Atlas Review Summary

## Pinned Workspace

- Workspace: `neural_atlas_stage2g_v3_failure_review_v1`
- Manifest digest: `61b7e9128e2d5f530f77bbfdb94fe9cddd7035d9f6120f7b2cbfb91113e5c374`
- Read-model digest: `c26b8a1bfe755e8c7c8d9ef991ab058be73ea35878ad952472c73f5a72d017ec`
- Adapter: `stage2g_v3_failure_review`
- Artifact validity: `VALID`
- Gate outcome: `FAIL`
- Evidence maturity: `SYNTHETIC_DIAGNOSTIC`
- Authority: `EXECUTION_BLOCKED`
- Raw payloads included: `false`
- Research recomputation performed: `false`

## Selected Evidence

| Field | Value |
| --- | --- |
| Label | LGD v1 matched ordering margin |
| Decision detail | Reported minimum check margin -0.084105444818; high-noise collapse-control inversion confirmed. |
| Source artifact | `stage2g_v3_failure_review_payload_v1` |
| Source digest | `7513ea87907410cfd83103f656cb512c4f946bd151800ff7dbb2a14eb9654fd2` |
| Source schema | `sno.known_geometry_stage2g_v3_failure_review.v1` |
| Source pointer | `/LGD_failure_adjudication/recorded_check_margin` |
| Split role | `DEVELOPMENT` |

## Reviewer Annotation

_No reviewer annotation._

The reviewer annotation is not source evidence and does not modify any gate, digest, claim class, or authority state.

## Blockers

- `FAIL_DEVELOPMENT_CHECK`
- `NO_RETRY`
- `CALIBRATION_BLOCKED`
- `MODEL_INFERENCE_BLOCKED`

## Limitations and Non-Claims

- Aggregate-only synthetic development evidence.
- The exact failing cluster and missingness stratum are not recoverable from persisted aggregates.
- The OOD miss is a frozen gate failure and not a confirmed structural defect.
- This UI read model does not establish latent geometry, model behavior, steering, safety, or production readiness.
- This review export does not establish latent geometry, topology recovery, model behavior, steering safety, or production readiness.
