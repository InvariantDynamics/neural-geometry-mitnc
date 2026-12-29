# Safety and Validation Plan

## Goal

Prevent SNO research, product demos, and reports from drifting into unsupported control, safety, biomedical, or scientific claims.

## Boundary

This plan governs claim safety, benchmark validation, steering gates, and release readiness. It does not define organizational policy outside this repo.

## Non-goals

- Do not authorize production steering.
- Do not define company-wide release policy.
- Do not certify biomedical, clinical, safety, or operational-control claims.
- Do not replace external review for high-stakes claims.

## Assumptions

- Claim discipline must be enforced before code and UI exist.
- Product copy can create unsafe affordances even when runtime code is absent.
- External evidence should remain attributed and bounded by its source.
- Executable software and governance artifacts exist, but scientific validation
  remains at L0 until preregistered held-out measurement and replication gates
  are executed successfully.

## Evidence class

This plan is a **mixed-status safety and validation artifact**. Some software
controls are implemented, while the scientific gates remain planned. It does
not certify scientific validity, steering safety, or release readiness.

## Claim gate

Every major claim must be classified:

- **Implemented:** validated by current repo code and artifacts.
- **Planned:** specified but not implemented.
- **Research hypothesis:** formalized and testable, not yet validated here.
- **External anchor:** supported by cited external literature or lab report.
- **Speculative:** plausible but not claim-ready.

Hard stop phrases unless directly supported:

- “proves”;
- “validated biomarker”;
- “safe steering”;
- “universal”;
- “ground truth manifold”;
- “understands biology.”

## Ontology compliance gate

Each framework or report must answer:

- What is the system or agent boundary?
- What is the mesh or relational substrate?
- What field or geometry is induced from it?
- What projection surface is used?
- What dimensions are collapsed or hidden?
- What curvature or distortion is measured?
- What navigation or decision path is evaluated?
- What remains unknown?

If a report cannot answer these, it is interpretive only.

## Visualization gate

A visualization is admissible only when paired with at least two of:

- intrinsic distance report;
- topology summary;
- held-out prompt or split robustness;
- intervention/path behavior comparison;
- baseline comparison;
- sensitivity analysis.

UMAP, PCA, t-SNE, and similar projections must be labeled as observer frames.

## Steering gate

Production steering is prohibited until all gates pass:

1. Offline benchmark passes against baselines.
2. Path naturalness metrics are stable across prompt perturbations.
3. Off-target behavior is measured and bounded.
4. Degradation or fluency metrics are measured where language generation is involved.
5. Frame metadata is complete.
6. Rollback or disable path exists.
7. Human approval boundary is explicit.

Until then, use only:

- simulated paths;
- offline activation experiments;
- report-only comparisons;
- product UI marked as analysis-only.

## Biomedical and scientific discovery gate

For biological, medical, or scientific claims:

- use external evidence class labels;
- cite primary sources;
- state cohort or dataset limitations when known;
- separate model-derived hypothesis from validated domain mechanism;
- avoid clinical or causal wording unless the source supports it.

Allowed phrasing:

> This result identifies a hypothesis candidate for further validation.

Disallowed phrasing without validation:

> This result discovers a validated biomarker.

## Validation ladder

> SME update note — Tomology diagnostics belong below claim-upgrading benchmark evidence. They are implemented metadata-only diagnostic tools for organizing observer-frame compatibility, ambiguity, residuals, and novelty candidates. They do not move the repo to L2 open-model benchmark evidence, and OSTR-derived signature/fidelity datasets or MFKAN surrogate observers remain future planned/research-hypothesis surfaces.

> ML/AI SME safety note — A surrogate observer can support triage only after calibration, abstention, and negative-control failure preservation are validated. Even then, it should not upgrade the ladder by itself: a calibrated predictor of diagnostic labels is not evidence of safe steering, causal mechanism discovery, clinical validity, or production readiness.

| Level | Name | Required evidence | Allowed claim |
| --- | --- | --- | --- |
| L0 | Documentation | coherent docs and citations | planned framework |
| L1 | Synthetic fixture | deterministic known-geometry tests | metric sanity |
| L2 | Open model benchmark | held-out prompt/template results | early empirical result |
| L3 | Multi-domain benchmark | cyclic, sequential, graph, operational domains | benchmarked pattern |
| L4 | Product artifact | stable report schema and UI consumption | product prototype |
| L5 | Runtime-gated analysis | policy gate, audit, rollback | controlled analysis surface |
| L6 | Production steering | explicit approval, safety evidence, monitoring | production capability |

Current engineering validation level: **L1** for deterministic synthetic metric sanity only. Scientific claim readiness remains **L0-equivalent**: no held-out known-geometry measurement, model-level validity, or safety claim is authorized.

## Required validation for plan/docs changes

- read changed files;
- check internal links;
- search for placeholder-marker drift;
- search for obvious secrets;
- verify evidence classes are preserved.

## Failure taxonomy

- **Frame invalid:** missing or inconsistent observer frame.
- **Projection artifact:** chart structure not supported by intrinsic checks.
- **Topology drift:** topology unstable across perturbations.
- **Metric instability:** result depends on arbitrary metric choice.
- **Control mismatch:** path reaches target but creates off-target behavior.
- **Claim overreach:** wording exceeds evidence class.
- **Operational leakage:** product document exposes private algorithms or runtime assumptions.

## Rollback

Rollback is a Git revert for documentation-only sections. Supported safety validators or report/product-copy checks must preserve audit records for any artifact that passed a safety gate.

## Risks

- **Gate bypass:** users treat recommendations as advisory only. Control: make gate status mandatory in reports.
- **Language drift:** product copy implies stronger evidence than artifacts support. Control: scan for hard-stop phrases and require claim classes.
- **Overblocking:** safety gates prevent valid research discussion. Control: allow hypothesis language when evidence class and limitations are explicit.
