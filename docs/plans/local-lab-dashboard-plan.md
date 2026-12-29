# Local Lab Dashboard and Structural Model Card Plan

## Goal

Build a local-first, metadata-only dashboard substrate for Neural Geometry Lab runs, models, prompt sets, gate reports, diagnostics, Hugging Face cache state, W&B offline run presence, and structural model-card exports.

## Boundary

This plan covers repo-local indexing and reporting only. It does not authorize a mutable dashboard, W&B cloud sync, raw payload rendering, production steering, benchmark claim upgrades, or private Horizon/DKM algorithm disclosure.

## Non-goals

- Do not render prompt text, logits, activations, hidden states, tensors, top-token payload rows, distance matrices, W&B files, model weights, or generated artifact payloads.
- Do not treat dashboard grades as scientific evidence.
- Do not replace benchmark gates with UI summaries.
- Do not require an external database or hosted service for the first version.

## Evidence class

The dashboard substrate is **metadata index infrastructure**. It can report artifact presence, claim classes, gate failures, diagnostic summaries, model-cache availability, and local run coverage. It cannot establish SNO, topology recovery, behavior alignment, arithmetic mechanisms, H1/H2, steering safety, or production readiness.

## Data model

> SME update note — Tomology outputs are indexable only as metadata summaries: tomography atlas, layer profile, pattern catalog, transition matrix, and OSTR. A dashboard may show claim class, package validation status, signature counts, ambiguity/novelty summaries, and failed gates, but must not render raw prompts, activations, logits, hidden states, tensors, top-token rows, metric arrays, or model outputs.

The local index treats the lab as a typed experiment graph:

| Entity | Source | Indexed metadata |
| --- | --- | --- |
| Model | `protocols/models/*.json`, `$HF_HUB_CACHE` | key, ID, revision, family, role, snapshot path, local availability |
| Prompt set | `protocols/prompt_sets/*.json` | ID, evidence class, topology, structure type, prompt count, operation metadata, limitations |
| Payload run | `payload_run_summary.json` | run ID, model ref, device, prompt-set count, artifact paths/checksums, W&B offline run ID, claim class |
| Gate report | `computed_gate_report.json` / contract gate reports | G1-G7 status, overall status, human-review flag, claim class |
| Family diagnostic | `cyclic_family_diagnostics.json` | per-family flags, G3 status, edge-rank recovery, topology failure summaries |
| Behavior diagnostic | `cyclic_behavior_diagnostics.json` | per-family top-1/top-3/top-5 rates and operation type |
| W&B offline run | `$WANDB_DIR/wandb/offline-run-*` | local directory name only; no file content |

## First executable surface

```sh
uv run ng-index-lab \
  --repo-root . \
  --output /tmp/ng-lab-index/lab_index.json
```

Optional scan roots allow indexing ad hoc payloads under `/tmp` without moving raw artifacts into Git:

```sh
uv run ng-index-lab \
  --repo-root . \
  --scan-root /tmp/ng-cyclic-operation-payload \
  --scan-root /tmp/ng-cyclic-operation-gates \
  --scan-root /tmp/ng-cyclic-operation-family-diagnostics \
  --scan-root /tmp/ng-cyclic-operation-behavior-diagnostics \
  --output /tmp/ng-lab-index/lab_index.json
```

Structural model cards and static dashboards are generated from the index:

```sh
uv run ng-model-card \
  --index /tmp/ng-lab-index/lab_index.json \
  --model-key pythia410m \
  --output /tmp/ng-lab-index/pythia410m_model_card.md

uv run ng-lab-dashboard \
  --index /tmp/ng-lab-index/lab_index.json \
  --output /tmp/ng-lab-index/dashboard.html

uv run ng-validate-lab-dashboard \
  --dashboard /tmp/ng-lab-index/dashboard.html \
  --index /tmp/ng-lab-index/lab_index.json

LAB_REPORT_DIR="$(mktemp -d /tmp/ng-lab-report-package.XXXXXX)"
uv run ng-lab-report-package \
  --repo-root . \
  --scan-root /tmp/ng-cyclic-operation-payload \
  --scan-root /tmp/ng-cyclic-operation-gates \
  --scan-root /tmp/ng-cyclic-operation-family-diagnostics \
  --scan-root /tmp/ng-cyclic-operation-behavior-diagnostics \
  --model-key pythia410m \
  --output-dir "$LAB_REPORT_DIR"

uv run ng-validate-lab-report-package \
  --report-dir "$LAB_REPORT_DIR"
```

## Dashboard path

The first dashboard consumes the index and remains read-only. The supported artifact is static HTML because it is testable, local, and claim-safe. A local server can be added later only if it keeps the same metadata-only boundary.

## Research-program timing

Visualization design is active work now, not a post-research afterthought. The
existing dashboard is sufficient to freeze a read model and wireframes using
real artifact IDs, digests, evidence classes, gate states, missing-evidence
states, and failure records.

Before the first new Pythia 70M model run, extend the dashboard only after the
Stage 2G and Stage 3A aggregate schemas are frozen. The first increment should
render the Stage 2F6 evidence package, the observer-frame/topology entry gate,
the model-ladder run state, and blocked or failed outcomes without reading raw
payloads or recomputing metrics. Refine cross-model and tomography views after
the 70M, 160M, and 410M aggregate schemas have survived real execution.

The passing Stage 2G metric-training lock and failed Stage 2G calibration lock
now provide the first real aggregate success/failure pair for this adapter. The
UI may render their lock IDs, contract digests, selected parameters, aggregate
nuisance-cell rates, consumed-once states, and stop boundary from the
[metric-training receipt](../reviews/stage2g-known-geometry-metric-training-lock-review-2026-08-02.md)
and
[calibration failure receipt](../reviews/stage2g-known-geometry-calibration-lock-review-2026-08-02.md).
It must not regenerate support, hide the failed gate, recommend post hoc
parameters, or imply that held-out or model execution is eligible.

The authoritative sequencing and claim boundary are in the
[Stage 2G model-entry and visualization readiness contract](stage2g-model-entry-and-visualization-readiness-contract-2026-08-02.md).

## Validation

- Indexer writes outside Git by default.
- Index declares `metadata_index_not_benchmark_claim`.
- Model cards declare `structural_model_card_not_benchmark_claim`.
- Static dashboards declare `metadata_dashboard_not_benchmark_claim`.
- Dashboard validation declares `dashboard_validation_not_benchmark_claim` and rejects obvious raw-payload leak markers or claim-upgrade language.
- Report packages declare `metadata_report_package_not_benchmark_claim` and bundle only metadata index, static dashboard, dashboard validation, and structural model cards.
- Report-package validation declares `report_package_validation_not_benchmark_claim` and checks package completeness, dashboard safety, and model-card safety text.
- Tests confirm prompt text and raw top-token rows are not copied into the index or model card.
- Tests confirm missing artifacts are visible as missing rather than silently accepted.
- Tests confirm failed gates remain visible in model cards.

## Risks and controls

- **Claim amplification:** Dashboard cards look authoritative. Control: put claim class, blocked claims, and failed gates at the top of every card.
- **Raw artifact leak:** Local artifacts may contain prompts or model outputs. Control: index only summaries and artifact metadata; never read raw behavior JSONL, safetensors, logits, or W&B internals.
- **Score gaming:** Aggregate grades can hide failures. Control: expose component gates and diagnostics; use readiness labels only as summaries.
- **Brittle cache parsing:** HF/W&B directory layouts can change. Control: treat cache state as optional metadata, not source of truth.
