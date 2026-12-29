# Current State Confidence Map

> Historical snapshot — This review predates the completed outside-Git Pythia
> payload runs, the computed Pythia 6.9B gate failure, and later OSTER work. Use
> [`../plans/project-assessment-and-next-stage-validation-trajectory-2026-07-13.md`](../plans/project-assessment-and-next-stage-validation-trajectory-2026-07-13.md)
> for the current assessment and execution sequence.

> 2026-07-13 control-plane delta — Formal v1 metric software semantics now have
> a frozen protocol, deterministic reference fixture, pure implementation, and
> fail-closed validator. The current eight legacy Pythia payloads have exact
> digest-bound dispositions: zero admitted, eight exploratory-only quarantines,
> zero unresolved. The metadata-only Stage 1 retrospective path imports without
> model-runtime dependencies. Confidence is high for these local software and
> governance controls, while confidence remains none for confirmatory SNO,
> topology recovery, behavior alignment, steering safety, or product authority.
> Stage 0 is remotely attested at reviewed SHA `27973e6`. The Stage 1 local
> closure pass now freezes an eight-row family disposition matrix: eight
> exploratory-only quarantines, seven manifest-ID collisions, zero retrospective
> admissions, eight aggregate exclusions, and one hash-bound historical Pythia
> 6.9B G3/G5 failure reference. No gate result was recomputed and the no-scan
> reporting path does not traverse lab artifacts. Stage 1 is remotely accepted
> on full SHA `111bcd6fa29afacee262c7c16660f946c1c614ee` by GitHub Actions run
> `29432773456`, where both required jobs passed. Stage 2A adds a contract-only
> known-geometry preregistration and leakage firewall. Stage 2B adds a
> deterministic, digest-only generator-validation path for exact coverage,
> semantic seed variation, matched controls, and observer-target isolation. It
> is not metric or measurement evidence. Stage 2C freezes the `PS_v1`
> pre-calibration decision, selection, failure, tie-break, and latent-instance
> uncertainty rules. Stage 2D now freezes the deterministic calibration-only
> `PS_v1` scale and threshold from disjoint calibration supports, with one of
> seven candidates satisfying every hard control. Stage 2E executed its held-out
> primary once against that unchanged lock and preserved a valid `FAIL_CONTROLS`
> result: one of four preserving cases was incorrectly rejected, while all
> destructive, no-geometry, and out-of-library controls passed. Replication was
> not executed and remains blocked. This is synthetic negative evidence, not
> model-facing or scientific validation. Stage 2F0 now freezes a contract-only
> redesign with permanent v1 primary quarantine, fresh disjoint v2 namespaces,
> a development nuisance grid, and a positive two-sided margin stop rule. It has
> not generated development, calibration, primary, or replication payloads.
> Stage 2F1 adds a validated, exact outside-Git execution plan with disjoint
> fit/scale-fit/threshold-fit/check roles and a 12-cell, 1,152-case workload.
> Stage 2F2 subsequently ran once after explicit authorization and passed every
> fixed-candidate nuisance cell with a strictly positive margin. This remains
> development-only synthetic evidence. Stage 2F3 now freezes the admitted
> procedure plus disjoint calibration, primary, and replication contracts; it
> reads no reserved support and grants no execution authority. Stage 2F4 now
> adds the fail-closed calibration runner, aggregate lock/package validators,
> and payload-free preflight. Calibration has not been executed; the next gate
> is a separate authorization decision.

## Goal

Give an approachable, claim-disciplined snapshot of where the Neural Geometry repository stands after the current validation push, what we can trust, what remains exploratory, and what should come next.

## Boundary

This review covers the repo-local Neural Geometry implementation and documentation state: supported Python package commands, synthetic validation gates, GPT-2-family and Pythia-family smoke plumbing, prompt-set and smoke-suite contracts, report-package validators, and planning documents.

## Non-goals

- Do not claim that H1/H2 are validated.
- Do not claim topology recovery on model activations.
- Do not claim steering, safety, clinical, regulatory, product, or deployment readiness.
- Do not treat local hardware readiness or GPT-2 smoke checks as benchmark evidence.

## Assumptions

- The authoritative validation surface is the supported command list in [`docs/validation.md`](../validation.md), the repo-local `pyproject.toml` entry points, and the committed test suite.
- Generated report outputs remain outside Git unless a future task explicitly promotes a small fixture or contract artifact.
- Untracked research drafts and local lab outputs are outside the supported repository state unless they are intentionally reviewed and committed.

## Evidence Class

This is an internal review artifact. It distinguishes implemented repository fact from synthetic-only evidence, exploratory smoke evidence, planned architecture, and open research risk.

## Validation Path

This review should be checked by reading the changed Markdown files, confirming internal links resolve, scanning for placeholder-marker drift, and scanning for secrets or private data. Because this artifact is documentation-only, Python tests are useful as a repository health check but do not validate the claims inside this review.

## Executive Snapshot

The repository has crossed from a documentation-only scaffold into a small but coherent executable validation package. The current strength is not scientific proof; it is disciplined plumbing: schemas, synthetic controls, prompt-set contracts, smoke-suite contracts, benchmark split/gate contracts, report rendering, and validators that reject common claim and artifact failures.

The central control invariant is working: every supported command is framed as synthetic-only, exploratory, or contract validation. Nothing in the supported path currently authorizes model-level SNO claims, topology-recovery claims, H1/H2 claims, or steering claims.

The next real threshold is the move from contract and smoke plumbing to a benchmark-grade local experiment. Split-role and gate-report fixtures now exist as contract-only guardrails, the benchmark run manifest is generated deterministically from those guardrails, metadata-only activation/behavior/metric-bundle manifests name future external lab artifacts, a contract-only benchmark report package declares baselines, controls, statistics, gate results, metric-bundle references, limitations, and failure taxonomy, and a metadata-only writer can emit those manifest envelopes outside Git. Actual activation/behavior/metric computation and explicit failure-report preservation still need to become executable outputs.

> SME update note — Since this snapshot was drafted, the repo added an implemented cyclic tomology diagnostic chain: abstraction decomposition, tomography atlas, layer profile, pattern catalog, transition matrix, and OSTR. Confidence is medium-high for plumbing and report-package validation, low for model-level scientific claims. These surfaces preserve ambiguity and novelty candidates; they do not validate SNO, topology recovery, behavior alignment, H1/H2, arithmetic mechanisms, or steering.

> ML/AI SME confidence note — The next ML threshold is not “train a richer model”; it is to define a leakage-resistant signature/fidelity dataset and show evidence that simple observers generalize under held-out frame, prompt-family, and model-family conditions. Confidence in any MFKAN-style observer should remain very low until it beats calibrated non-neural baselines and survives negative controls.

## Implemented Surface

| Surface | Implemented Fact | Evidence Class | Current Confidence |
| --- | --- | --- | --- |
| Python package and CLI surface | `pyproject.toml` defines supported `ng-*` commands; tests run through `uv run pytest`. | Repository implementation | High |
| Cluster manifest validation | `ng-validate-cluster-manifest` rejects prompt/activation payload fields and prompt-level confirmatory clustering. | Contract validation | High |
| Synthetic fixtures | Circle, line, tree, and destructive-projection fixtures are deterministic and tested. | Synthetic sanity | High |
| Synthetic metric reports | Projection Shadow Error sanity reports pass preserving fixtures and fail the destructive-projection control. | Synthetic metric sanity | Medium-high |
| Synthetic topology reports | Threshold-graph signatures classify synthetic fixtures and fail destructive projection. | Synthetic topology sanity | Medium |
| Synthetic sensitivity | Count/seed sensitivity rows preserve positive/control expectations. | Synthetic metric sanity | Medium-high |
| Synthetic report packages | Metric, sensitivity, and topology report packages render JSON/Markdown and validate claim class, limitations, and controls. | Synthetic report-package validation | High |
| Prompt-set validation | `ng-validate-prompt-set --all` checks prompt-set schema, structure coverage, grouped aggregation, and payload hygiene. | Fixture contract validation | High |
| Smoke-suite spec validation | `ng-validate-smoke-suite-spec` checks suite membership, positive/control separation, expected layer-index policy, and payload hygiene, including the Pythia 410M suite spec. | Exploratory suite contract validation | High |
| GPT-2-family and Pythia-family smoke checks | `ng-smoke-gpt2` loads small models, captures hidden-state summaries, derives distances, and emits exploratory structure reports. | Exploratory model smoke | Medium |
| Smoke-suite summaries/packages | Precomputed structure reports are summarized and packaged with expected layer-policy matching and positive/control split checks. | Exploratory smoke-package validation | Medium-high |
| Benchmark split/gate/run/artifact/report contracts | `ng-build-benchmark-run-manifest` emits a deterministic contract-only run manifest; `ng-build-benchmark-emitted-manifests` writes metadata-only emitted manifest envelopes outside Git; `ng-plan-cyclic-benchmark` writes a Pythia 410M cyclic benchmark execution plan; `ng-run-cyclic-benchmark` has tested payload-writing helpers for outside-Git activation, behavior, and metric-bundle payloads; `ng-validate-benchmark-contract` validates split-role coverage, declared unit/cluster/template/seed split isolation, G1-G7 gate fields, benchmark run-manifest artifact hashes and references, metadata-only activation/behavior/metric-bundle manifests, contract-only benchmark report packages, cluster hash, split role, hook point, normalization, metric-family coverage, report baselines, controls, statistics, metric-bundle references, failure taxonomy, prompt-level resampling rejection, artifact/run/report consistency, and claim-blocking behavior. | Benchmark contract validation | Medium-high |
| Tomology diagnostic chain | `ng-diagnose-cyclic-abstraction-decomposition`, `ng-cyclic-tomography-atlas`, `ng-cyclic-tomology-layer-profile`, `ng-cyclic-tomology-pattern-catalog`, `ng-cyclic-tomology-transition-matrix`, and `ng-cyclic-tomology-open-registry` produce metadata-only observer summaries with validators and report packages. | Diagnostic metadata validation | Medium-high for plumbing, low for model claims |
| Dual-Mac worker readiness | M5 Pro worker checks and bootstrap planner exist for local operations. | Local workstation operations | Medium-high |

## Confidence Table

| Claim Or Capability | Confidence | Why | Residual Risk | Next Gate |
| --- | --- | --- | --- | --- |
| The repo has a reproducible minimal Python validation package. | High | `uv run pytest` passed after the latest validation work; CLI entry points are declared and tested. | Environment drift across machines can still happen. | Keep `uv` commands as the authoritative validation path. |
| Synthetic fixture generation is deterministic and useful for plumbing tests. | High | Fixtures are simple, local, tested, and include a destructive control. | Synthetic geometry is not model geometry. | Add fixture-regeneration/golden-output policy if committed fixtures appear. |
| Synthetic Projection Shadow Error plumbing behaves correctly on toy known geometries. | Medium-high | Positive/control behavior is tested and packaged. | Scale fitting and toy geometry do not establish model-activation metric validity. | Add model-activation metric reports only behind exploratory evidence class. |
| Synthetic topology adapter catches simple topology distortion. | Medium | Threshold-graph signatures detect expected synthetic classes and destructive projection failure. | This is not persistent homology and can miss topology failures outside the adapter assumptions. | Add PH or stronger topology summaries only after benchmark artifacts stabilize. |
| Prompt and suite contracts reduce false evidence from malformed fixtures. | High | Validators reject missing structure, self-controls, duplicate IDs, invalid expected layer policies, and payload leakage. | They validate artifact shape, not model behavior. | Link prompt-set and suite validation into every benchmark run manifest. |
| Split-role, gate-report, run-manifest, artifact-manifest, and report-package contracts reduce premature benchmark authority. | Medium-high | Validator rejects missing split roles, declared unit/cluster/template/seed leakage, missing G1-G7 gate fields, missing run-manifest artifact references, invalid layer policies, artifact hash drift, run/artifact/report metadata mismatches, missing cluster/statistical metadata, prompt-level resampling, missing metric-family coverage, missing baselines/controls/failure taxonomy, raw activation/behavior/metric payload fields, and nonblocking required gates. | The current emitted-manifest writer is metadata-only and does not compute benchmark payloads. | Connect these contracts to the local benchmark runner. |
| GPT-2-family and Pythia-family smoke runs prove extraction plumbing exists. | Medium | Small-model runs cover loading, hidden-state summaries, grouped aggregation, distances, and permutation-smoke reporting. | Weak smoke gates may pass or fail for reasons unrelated to robust structure recovery; Pythia 160M exposed an embedding-layer false-positive control, now controlled in suite summaries by expected layer-policy matching. | Preserve smoke as exploratory; build benchmark gates separately. |
| Current report packages are safe for internal review surfaces. | Medium-high | JSON/Markdown are rendered from the same source summaries and validators check claim class and limitations; benchmark report-package validation now exists as a contract fixture. | Product consumers may over-read synthetic, smoke, or contract-only reports. | Add product-facing report schema only after benchmark-emitted report packages exist. |
| The project is ready for first benchmark-grade local experiment. | Low-medium | Much of the manifest-envelope plumbing exists, but benchmark-emitted activation, behavior, and metric-bundle payload computation is still missing. | Premature benchmark interpretation would create false confidence. | Implement the local cyclic benchmark runner that writes payloads outside Git and emits these manifests. |
| H1/H2 have supporting evidence in this repo. | Very low | Current model work is exploratory smoke only. | Any stronger claim would violate repo claim discipline. | Require benchmark protocol, split D replication, controls, and statistics. |
| Steering or intervention safety is supported. | None | Production steering and safety certification are explicitly out of scope. | UI/demo pressure could blur analysis vs. control. | Require `simulation_only` contracts before path/intervention artifacts. |

## Validation Trajectory Map

“Roadmap” implies calendar pressure. This project needs an artifact-gated trajectory. A better term is **Validation Trajectory Map**: it shows what must become true before the next class of claims can exist.

```mermaid
flowchart LR
  A[Planning Scaffold\nclaim discipline, evidence map, plans] --> B[Executable Validation Package\npyproject, tests, ng-* CLIs]
  B --> C[Contract Baseline\ncluster manifests, prompt sets, smoke suites]
  C --> D[Synthetic Geometry Workbench\ncircle, line, tree, destructive control]
D --> E[Synthetic Metric + Topology Gates\nProjection Shadow Error sanity, threshold signatures]
  E --> F[Report Package Layer\nJSON + Markdown, claim class, limitations]
  C --> G[Exploratory Model Smoke\nGPT-2/Pythia hidden-state summaries]
  G --> H[Smoke Suite Summaries\npositive/control split checks]
  H --> I[Smoke Report Packages\nreviewable exploratory artifacts]
  F --> J[Benchmark-Grade Contracts\nsplit roles, gate reports, manifests]
  I --> J
  J --> L[Benchmark Report Validation\nbaselines, cluster stats, failure taxonomy]
  L --> K[First Local Benchmark\ncyclic weekday/month with controls]
  L --> M[Product Artifact Contract\nFrame Explorer, Manifold Atlas fields]
  M --> N[Simulation-Only Path Analysis\nno live steering]
  L --> O[Expanded Benchmark Suite\nsequential, graph/tree, operational toy]

  classDef done fill:#d8f3dc,stroke:#2d6a4f,color:#081c15;
  classDef partial fill:#fff3bf,stroke:#b08900,color:#3a2a00;
  classDef future fill:#e9ecef,stroke:#6c757d,color:#212529;
  classDef blocked fill:#ffe3e3,stroke:#c92a2a,color:#3b0a0a;

  class A,B,C,D,E,F,H,I done;
  class G,J,L partial;
  class K,M,N,O future;
```

## Current State By Layer

| Layer | State | Confidence | Notes |
| --- | --- | --- | --- |
| Claim discipline | Strong | High | Docs repeatedly separate synthetic, smoke, planned, and unsupported claims. |
| Repo hygiene | Good but noisy | Medium | Supported code is clean; many unrelated untracked research drafts remain outside the committed path. |
| Synthetic validation | Solid | High for plumbing, low for model claims | This is the strongest current executable layer. |
| Model smoke | Useful but bounded | Medium | Good for extraction sanity, not for scientific inference. |
| Statistics | Contracted but under-executed | Low-medium | Cluster-manifest, artifact-manifest, metric-bundle, and benchmark-report-package rejection exist for prompt-level units, correction, alpha, effect-size, resampling counts, and metric-family coverage; benchmark-computed statistical reports remain pending. |
| Artifact contracts | Partially implemented | Medium | Synthetic/smoke report packages, metadata-only activation/behavior/metric-bundle manifests, and a benchmark report-package contract exist; frame and path/intervention schemas remain planned. |
| Product bridge | Planned | Low | Product docs can point at report packages, but no product artifact schema is frozen. |
| Steering/path analysis | Planned only | None for runtime | Keep simulation-only gates before any path artifact. |

## What Is Strong Now

- The repo no longer depends on prose alone; it has executable commands and tests.
- Synthetic positive/control discipline is clear and repeated across metric, topology, sensitivity, and report-package layers.
- Prompt-set and smoke-suite validators reduce accidental fixture and layer-policy drift before model runs.
- Benchmark split/gate/run-manifest/report-package contract validation now rejects missing split roles, declared split leakage, incomplete G1-G7 gate reports, missing run-manifest artifact references, invalid layer policies, artifact hash drift, missing cluster/statistical metadata, missing metric-family coverage, missing baselines/controls/failure taxonomy, and prompt-level resampling; the run-manifest fixture is generated from the referenced contracts.
- Report packages force machine-readable claim class and human-readable limitations to stay aligned.
- The docs consistently avoid turning smoke outputs into benchmark claims.

## What Is Still Weak

- Split-role and gate-report contracts exist only as contract fixtures; no benchmark runner emits them yet.
- The supported benchmark run manifest links split assignments, model/frame policy, smoke-suite spec, gate-report contracts, activation/behavior metadata manifests, and a metric-bundle manifest; an execution-plan writer, payload-writing helpers, and metadata-only writer exist, but a full local Pythia 410M payload run has not been executed in the committed validation record.
- Model activation metrics remain exploratory; no supported benchmark report validates Projection Shadow Error or Projection Shadow score on activations.
- Synthetic topology uses a threshold-graph adapter, not persistent homology or robust topology recovery.
- Product and UI surfaces are not ready to consume anything beyond internal report-package artifacts.
- Existing plan docs now treat the former roadmap surface as a Validation Trajectory Map; remaining legacy filename references should be read as compatibility labels, not schedule commitments.

## Better Names Than Roadmap

Use terms that emphasize evidence gates instead of schedule promises:

| Candidate | Use When | Tone |
| --- | --- | --- |
| Validation Trajectory Map | Overall project sequence | Best default |
| Evidence Ladder | Claim-readiness levels | Scientific |
| Gate Sequence | Engineering execution order | Operational |
| Execution Field Map | Cross-workstream view | Systems-oriented |
| Research Flight Plan | Lab/runbook sequence | Approachable |
| Artifact Maturity Map | Contract/report evolution | Product bridge |

Recommended repo term: **Validation Trajectory Map**.

## Suggested Next Gates

| Order | Gate | Why It Matters | Done When |
| --- | --- | --- | --- |
| 1 | First local cyclic benchmark payload run | Converts the Pythia 410M runner from tested helpers into a controlled benchmark attempt. | Weekday/month positives and shuffled/letter controls run with split-aware reporting and write payloads outside Git. |
| 2 | Benchmark failure preservation | Keeps negative/control failures reviewable instead of silently overwriting them. | Failed gate reports and report packages are preserved with claim-blocking status and failure taxonomy. |
| 3 | Product artifact field map | Lets Horizon/Neural Atlas consume reports without private internals. | Every UI field maps to a stable report-package field. |
| 4 | Simulation-only path contract | Prevents analysis artifacts from being mistaken for live steering. | Path/intervention artifacts require `simulation_only=true`, baselines, off-target checks, and safety limitations. |

## Risks And Rollback

The main risk is interpretive: readers may over-read synthetic controls or smoke reports as evidence for the scientific thesis. The mitigation is to keep claim classes explicit, keep unsupported claims marked as low or none, and require benchmark-grade contracts before any stronger language appears.

Rollback is simple because this is a docs-only artifact: remove this file and its index row from [`README.md`](README.md), or replace the confidence rows with a stricter review if later validation changes the supported surface.

## Bottom Line

Confidence is high that the repository now has disciplined validation plumbing. Confidence is deliberately low that the repository has proven the scientific thesis. That is the correct state.

The project should keep advancing by adding contracts that prevent false authority before adding larger models, richer topology, or product surfaces.
