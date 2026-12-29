# Local MacBook Validation Plan

## Goal

Define the lowest-cost local validation path for SNO metrics before scaling to larger models or cloud GPUs.

## Boundary

This plan covers MacBook-first validation for artifact contracts, cluster-aware manifests, synthetic fixtures, GPT-2-scale activation extraction, and small-model metric sanity checks. It does not authorize cloud benchmark runs, production steering, product UI, or claims that H1/H2 are validated.

## Non-goals

- Do not spend cloud GPU budget before local contract and metric checks pass.
- Do not run Scout-class or large-model experiments before GPT-2/Pythia/TinyLlama gates are clean.
- Do not use prompt-level resampling for confirmatory statistics.
- Do not treat recovered weekday circles as proof that the SNO metrics are validated.
- Do not add model weights, activation dumps, generated tensors, or cache directories to Git.

## Assumptions

- Local iteration should start with CPU/MPS-capable tools on Apple Silicon.
- `uv` is available locally, but `torch` and `transformer_lens` are not installed in the current environment.
- GPT-2 small is the first local activation target because it is cheap and compatible with TransformerLens activation caching.
- Cluster-aware manifests are required before confirmatory permutation tests.
- Pythia and TinyLlama are scale-up targets only after metric and manifest checks pass locally.

## Evidence class

This is a **mixed-status local validation artifact**. It defines evaluation order and acceptance criteria, and some local smoke, benchmark-planning, payload-helper, and diagnostic surfaces are now supported. It does not assert benchmark evidence, model fit, distributed throughput, or steering readiness.

## Evaluation-first success criteria

Before changing models, prompts, or metrics, each local run must define:

- concept family;
- expected geometry;
- observer frame;
- cluster unit;
- split role;
- metric under test;
- negative control;
- validation command;
- output artifact path;
- evidence class.

Minimum first-pass criteria:

- synthetic circle, line, and tree fixtures behave as expected;
- invalid frame manifests fail predictably;
- confirmatory statistical metadata rejects prompt-level clustering;
- GPT-2 weekday extraction, if run, emits frame, activation, behavior, and cluster manifests;
- letters control remains a negative control for false cyclic topology and geodesic advantage.

## Local model ladder

Use one lever at a time. Do not change model family, metric definition, and prompt design in the same debugging step.

1. **Synthetic fixtures**: circle, line, tree, destructive projection, invalid frame.
2. **GPT-2 small**: first activation geometry smoke test through TransformerLens.
3. **Pythia 70M / 160M / 410M**: controlled architecture family for scale and layer-depth checks. Status: `pythia70m`, `pythia160m`, and `pythia410m` are registered and have exploratory local smoke runs for weekday, month, and grouped multi-template letter positive/control pairs. Pythia 160M defaults to layers `[6, 12]` because its embedding layer produced a grouped-letter shuffled-control false positive during local smoke testing. Pythia 410M defaults to layers `[12, 24]` for the current exploratory smoke policy.
4. **TinyLlama 1.1B**: first small Llama-family proxy if local memory allows.
5. **Mistral/Qwen/Phi-class local models**: optional medium local probes after contracts, fixtures, GPT-2, and negative controls are stable.
6. **Quantized large local models**: feasibility experiments on the 36GB M5 Max only after the medium local path is reproducible.
7. **Two-Mac local extraction**: parallel extraction or layer-split/RPC experiments only after single-node outputs are deterministic.
8. **Cloud or homerack GPU models**: only after local H1/H2 plumbing passes on small and medium models with negative controls.

## Local hardware tiers

The current local hardware plan includes a 36GB M5 Max and an M5 Pro worker. This changes the local iteration ceiling, but not the validation order.

### Tier H0: Contract and fixture path

Runs on any local machine and does not require model dependencies.

Required before model work:

- package import check;
- artifact contract self-tests;
- cluster manifest validation;
- prompt-level confirmatory resampling rejection;
- deterministic synthetic fixtures.

### Tier H1: Single-node small model path

Primary target: GPT-2 small and Pythia-family smoke tests.

Purpose: verify activation extraction, frame metadata, cluster manifests, and metric reports.

Supported tooling candidates:

- TransformerLens through PyTorch/MPS or CPU fallback;
- direct PyTorch/Hugging Face extraction only if TransformerLens blocks.

### Tier H2: Single-node medium model path

Primary target: locally feasible 7B-24B-class or smaller modern quantized models.

Purpose: test architecture portability and cluster permutation pipeline scale without cloud spend.

Supported tooling candidates:

- MLX / `mlx-lm` for Apple Silicon inference and hidden-state extraction if the installed version exposes the required intermediate states;
- `llama.cpp` or compatible bindings if they expose reproducible hidden-state or layer-output access sufficient for SNO metrics.

Acceptance gates:

- measured memory footprint recorded;
- model, quantization, tokenizer, tool version, device, and extraction method recorded;
- hidden-state extraction validated against a small deterministic prompt set;
- activation artifacts remain outside Git;
- outputs remain exploratory until split and gate criteria pass.

### Tier H3: Single-node large quantized feasibility path

The 36GB M5 Max may make some quantized large-model probes feasible locally. Treat each candidate model as a feasibility experiment until measured.

Candidate uses:

- layer-sampled extraction rather than full-layer capture;
- small prompt batches;
- weekday/month/letters smoke tests;
- memory and throughput characterization.

Non-goals:

- do not treat a successful load as benchmark validation;
- do not claim full-model parity with cloud GPU runs;
- do not run Split D replication on an unverified local extraction path.

### Tier H4: Two-Mac local extraction path

Preferred first mode: run independent extraction jobs on the M5 Max and M5 Pro, then merge report artifacts by manifest.

Layer-split or RPC inference is a later engineering option. It must not become a confirmatory benchmark path until the team records:

- network topology and transport;
- exact model and quantization artifacts on each node;
- deterministic prompt ordering;
- cross-node version compatibility;
- retry and partial-failure behavior;
- whether hidden-state tensors are identical or acceptably equivalent to single-node extraction.

Use two-node execution to reduce wall-clock time only after single-node correctness is established.

### Tier H5: Cloud replication path

Cloud GPUs should be reserved for frozen-pipeline replication or large condition sweeps, not metric debugging.

Cloud entry gates:

- contracts and cluster manifests pass locally;
- synthetic fixtures pass locally;
- GPT-2 and at least one medium local model path emit reproducible reports;
- negative controls pass or failures are documented;
- Split D replication plan is frozen;
- storage and cost envelope are recorded.

## Cluster manifest requirement

Every saved activation or behavior artifact must reference a cluster manifest record. The statistical unit is the cluster, not the individual prompt.

Required cluster fields:

```json
{
  "schema_version": "sno.cluster_manifest.v0",
  "cluster_id": "string",
  "concept_family": "weekday|month|letter|age|synthetic|custom",
  "exemplar": "string",
  "template_id": "string",
  "seed": 42,
  "split_role": "METRIC_TRAINING|CALIBRATION|PRIMARY_EVALUATION|REPLICATION",
  "prompt_ids": ["string"],
  "model_id": "string",
  "frame_id": "string"
}
```

Rules:

- `cluster_id` must be stable for identical concept, exemplar, template, seed, model, and frame semantics.
- Confirmatory permutation or bootstrap tests must declare a clustering unit such as `concept_exemplar_template_seed`.
- Confirmatory inference must reject `prompt`, `prompt_id`, or `individual_prompt` as the clustering unit.
- Split A/B/C/D maps to `METRIC_TRAINING`, `CALIBRATION`, `PRIMARY_EVALUATION`, and `REPLICATION`.

## GPT-2 extraction smoke test

Purpose: verify local activation extraction and manifest wiring, not validate the research hypotheses.

Candidate tool: TransformerLens `HookedTransformer.run_with_cache` with residual stream activations such as `resid_post` at the final token.

Smoke-test outputs:

- model manifest;
- frame manifest;
- cluster manifest;
- activation manifest with tensor shape and checksum;
- behavior manifest for weekday-token distribution when available;
- local metric report marked as exploratory or synthetic/model-smoke evidence.

Acceptance gates:

- run is deterministic under fixed seed where supported;
- activation tensors are not committed to Git;
- manifest links resolve;
- expected layer and token position are explicit;
- negative controls are present before any hypothesis-facing claim.

## Local dependency gate

Before GPT-2 extraction can run locally, the repo needs an explicit Python environment contract.

Current observed local state:

- `uv` is installed;
- Python is available;
- `torch` is not installed;
- `transformer_lens` is not installed.

Required next dependency decisions:

- supported Python version for the project environment;
- whether to use `pyproject.toml` plus `uv` for research dependencies;
- whether Apple Silicon MPS is a required or optional execution path;
- where model cache and activation cache directories live outside Git.

## Statistical test gate

Before any H1/H2 claim-facing local run:

- use A/B/C/D split roles;
- keep metric training, calibration, primary evaluation, and replication disjoint;
- use cluster-aware permutation or hierarchical bootstrap;
- record permutation count, correction method, alpha, effect-size type, and clustering unit;
- include letters or other linear concepts as negative controls;
- emit a machine-readable gate report.

## Recommended local sequence

1. Promote or replace the v1.2 artifact contract reference so it imports without third-party dependencies. Status: reference retained separately; supported package work lives under `src/neural_geometry`.
2. Add `protocols/cluster_manifest_schema.json` or equivalent schema after selecting the schema format. Status: implemented as `sno.cluster_manifest.v0` with Python validator as executable source of truth.
3. Add validation tests that reject prompt-level confirmatory clustering. Status: implemented in `tests/test_cluster_manifest.py`.
4. Add synthetic fixture tests for circle, line, tree, and destructive projection. Status: implemented through `ng-synthetic-fixture` and `tests/test_synthetic_fixtures.py`.
4a. Add synthetic metric sanity reports. Status: implemented through `ng-synthetic-metric-report` and `tests/test_metric_reports.py`; destructive projection is the expected failing control.
5. Add a documented GPT-2/TransformerLens extraction command only after dependencies are declared. Status: superseded for the first smoke path by direct Hugging Face GPT-2-family extraction through `ng-smoke-gpt2`; TransformerLens remains optional future tooling.
6. Run weekdays and letters as exploratory local smoke tests. Status: implemented for weekdays, months, letters, grouped multi-template letters, and shuffled-label controls.
7. Add Pythia and TinyLlama only after GPT-2 local extraction and negative controls are stable. Status: Pythia 70M, 160M, and 410M are active architecture-portability targets; TinyLlama remains pending.

## Validation path

For this plan:

- read changed files;
- check local Markdown links;
- search for placeholder-marker drift;
- search for obvious secrets;
- confirm all model-result language remains planned or exploratory.

When code enters the repo, update [`docs/validation.md`](../validation.md) with exact commands before reporting completion.

## Risks and rollback

- **Environment drift:** Python and ML dependencies behave differently across macOS versions. Control: pin environment metadata before running extraction.
- **Prompt-level pseudoreplication:** prompt count inflates significance. Control: cluster-aware tests are mandatory for confirmatory inference.
- **Small-model overclaim:** GPT-2 smoke tests are mistaken for H1/H2 validation. Control: label outputs exploratory until split/gate criteria pass.
- **Cache leakage:** downloaded models or activation tensors enter Git. Control: keep model and activation caches outside source control.
- **Metric debugging confusion:** model, prompt, and metric changes happen together. Control: change one lever at a time.

Rollback is a Git revert while this remains documentation. Future code rollback must preserve failure reports if they inform later benchmark design.
