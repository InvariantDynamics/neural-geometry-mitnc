# Horizon Neural Tomography and Quantum Geometry Forecasting Program

## Goal

Define a higher-level research and engineering program that integrates Horizon, OSTER-style signal registration, neural tomography, classical geometry reconstruction, MFKAN-style surrogate observers, and quantum geometry forecasting without upgrading any current artifact into evidence beyond its validated class.

The central thesis is:

> Neural tomography reconstructs candidate latent neural geometry from partial, uncertain, provenance-rich observations. Horizon is the live experiment-and-observation control plane. OSTER is the raw and derived signal registry. Classical reconstructors propose and score candidate geometries. Quantum circuits are an optional falsifiable forecasting branch that tests whether quantum sampling, kernels, or probability estimation improve inference over constrained candidate geometry spaces.

## Boundary

In scope:

- prompt experiments as scientific instruments;
- activation, behavior, trace, and intervention observations under declared observer frames;
- append-only raw and derived signal registration;
- partial geographies, local charts, graph patches, trajectories, invariants, uncertainty fields, and candidate geometries;
- classical reconstruction baselines before neural or quantum methods;
- MFKAN-style models as diagnostic or reconstruction candidates only after baseline and split discipline exists;
- Qiskit/IBM-style quantum kernels, QAOA/QUBO assembly, variational likelihood models, and amplitude-estimation prototypes as benchmarked research branches.

Out of scope until explicitly gated:

- claims of quantum advantage;
- claims that a reconstructed geometry is the true latent geometry;
- hardware quantum jobs without a named classical baseline and compact problem mapping;
- steering, safety certification, biological, medical, regulatory, or production-control claims;
- treating dashboard visualizations as validation.

## Non-goals

- Do not make quantum computing a dependency of the core tomography pipeline.
- Do not start with hardware execution.
- Do not collapse OSTER into a flat feature table.
- Do not treat aggregate tomographic feature rows as full partial geographies.
- Do not let MFKAN or quantum layers bypass graph, spectral, Bayesian, particle, and simple supervised baselines.

## Assumptions

- Neural systems expose only partial views of latent structure through activations, behavior, traces, projections, and interventions.
- The primary scientific object is not a full activation dump; it is a partial observation with a declared measurement operator, uncertainty, provenance, and claim boundary.
- Current repo artifacts already provide pieces of the substrate: synthetic controls, prompt fixtures, model smoke runners, tomographic scan/readout tooling, cyclic tomology metadata, OSTR diagnostics, signature/fidelity observer rows, activation-backed aggregate rows, MFKAN-style diagnostic runners, model ladders, and metadata-only lab dashboards.
- Quantum methods become meaningful only after the candidate-space encoding, target, oracle or energy function, and classical baselines are explicit.

## Evidence class

This document is a **program-level research and engineering plan**. It does not establish SNO validity, topology recovery, latent-state recovery, DSSM truth, quantum utility, behavior alignment, steering readiness, or production safety. It classifies where existing implemented surfaces fit and defines a contract-first path for future work.

## Program layers

| Layer | Role | Current repo mapping | Status |
| --- | --- | --- | --- |
| Horizon Orchestrator | Selects prompt experiments, model runs, measurement plans, and next probes. | Product/Horizon planning docs, model ladder planning, smoke-suite specs. | Planned/integrating. |
| Prompt Experiment Registry | Stores prompt families, perturbations, expected invariants, and measurement intent. | `protocols/prompt_sets`, smoke suite specs, prompt-set validators. | Implemented diagnostic substrate. |
| Model Workbench | Runs local/instrumented models and preserves model/checkpoint/runtime provenance. | GPT-2/Pythia/TinyLlama smoke runners, model registry, local lab runbooks. | Implemented for small local runners; broader workbench planned. |
| Tomography Probe Layer | Captures activation, behavior, trace, projection, and intervention observations. | Smoke runner hidden-state summaries, activation extraction contracts/reports, cyclic benchmark payload helpers. | Partially implemented; full tap planned. |
| OSTER Signal Registry | Append-only raw and derived signal registry for observations, partial geographies, candidates, reconstructions, and failures. | Current OSTR is an open-set tomology registry; OSTER generalizes it from diagnostic novelty rows to raw/derived signal records. | Planned. |
| Geometry Engine | Builds local charts, graph patches, trajectories, spectral/topological signatures, and uncertainty fields. | Synthetic metric/topology controls, structure recovery, cyclic atlas/profile/catalog/transition diagnostics. | Partially implemented as diagnostic metadata. |
| Classical Reconstruction Engine | Proposes and scores candidate global geometries from partial geographies. | Baseline observers, surrogate datasets, MFKAN-style diagnostic runners, activation observer gates. | Implemented as diagnostic observers; true candidate-geometry reconstruction planned. |
| Quantum Geometry Forecaster | Optional plug-in returning kernel similarities, QUBO/QAOA samples, variational scores, or probability estimates. | No core implementation should be assumed yet. | Research branch planned. |
| Dashboard / Lab Console | Shows coverage, uncertainty, candidates, failed gates, and claim limits without raw payload leaks. | Metadata-only local lab index/dashboard/report packages/model cards. | Implemented for metadata-only visibility. |

## Core mathematical object

Each model run should be represented as:

```text
R = (M, P, theta, t, A, Y, Pi, epsilon)
```

where `M` is the model identity, `P` is the prompt or prompt family, `theta` is runtime/configuration metadata, `t` is token or time index, `A` is the observed activation or state stream when available, `Y` is external behavior, `Pi` is the measurement/projection operator, and `epsilon` is measurement uncertainty.

The hidden object is a candidate latent neural geometry `G*`. It is never directly observed. Observations are partial projections:

```text
y_i = Pi_i(G*) + epsilon_i
```

The reconstruction problem is posterior inference over candidate geometries:

```text
p(G | y_1, ..., y_n, I)
```

where `I` contains declared invariants: metric summaries, neighborhood graphs, cycle structure, spectral signatures, persistent-topology summaries, chart-transition consistency, causal perturbation response, prompt symmetries, and uncertainty estimates.

## OSTER v0 object model

OSTER should preserve a strict distinction between observed, derived, inferred, and forecast structure.

### `ModelSpec`

Records model identity, family, architecture, checkpoint hash, runtime configuration, and instrumentation level.

### `PromptSpec`

Records prompt family, perturbation group, experimental intent, expected invariants, and raw prompt handling policy. Public or committed OSTER summaries must not render private prompt text unless the prompt set is explicitly safe and already committed.

### `TomographyObservation`

Records `run_id`, `model_id`, `prompt_id`, layer or state index, token/time index, component, projection operator, raw tensor reference if any, measurement uncertainty, timestamp, and raw-payload boundary flags.

### `PartialGeography`

Records local chart, trajectory, graph patch, manifold patch, or topological signature derived from one or more observations. It carries metric, spectral, topological, causal, symmetry, and uncertainty fields with provenance.

### `CandidateGeometry`

Records graph-atlas, manifold-atlas, stratified-space, trajectory-field, or hybrid reconstructions, their source partial geographies, method, posterior score, validation metrics, uncertainty, and failed checks.

### `ReconstructionAttempt`

Records successful and failed reconstruction runs. Failed reconstructions are evidence about constraints, ambiguity, observer shadows, and missing coverage.

### `QuantumJobRecord`

Records only compact, benchmarked quantum experiments: method, backend, circuit depth, qubit count, shots, result reference, noise model, and named classical baseline reference.

## Existing artifact fit

Current tomographic feature rows and activation-aligned rows are **derived aggregate observer rows**, not OSTER itself. They can become OSTER-derived records after the object model exists.

Current feature-family ablations fit as a narrow calibration gate:

> Do aggregate derived features carry structural signal, or are they dominated by panel, model, layer, activation-scale, or leakage-adjacent artifacts?

This is useful but not central. It should be shelved until the higher-level OSTER/partial-geography schema is stable.

Current MFKAN-style runners are diagnostic observers over aggregate rows. A future reconstruction-grade MFKAN should instead learn local chart transitions, multi-fidelity upscaling, uncertainty-aware missing-patch estimates, or active-tomography acquisition scores.

## Quantum workstream

Quantum enters only as an optional comparison layer after synthetic candidate geometry tasks and classical baselines exist.

### Q1: Quantum kernels over partial-geometry fingerprints

Input: compact fingerprints containing spectral, topological, metric, uncertainty, and reconstructor-coefficient summaries.

Task: classify or cluster geometry families under partial/noisy observation.

Baselines: RBF kernel, polynomial kernel, graph kernels, random Fourier features, logistic/MLP/GBM, KAN-style classifiers.

Success condition: improved separability, calibration, robustness, or low-observation performance at a justified cost.

Near-term status: cleanest first Qiskit/Aer simulator experiment.

### Q2: QAOA/QUBO candidate atlas assembly

Input: local patches and candidate chart adjacencies with compatibility, cycle, degree, transition, and uncertainty penalties.

Task: sample low-energy candidate assemblies.

Baselines: greedy graph stitching, beam search, integer programming, simulated annealing, MCMC, genetic search.

Success condition: better top-k containment of true synthetic geometry, sample diversity, or energy per compute budget on small ground-truth tasks.

Near-term status: valid only after the assembly energy function exists.

### Q3: Variational quantum likelihood models

Input: compact partial-geography fingerprints or candidate-observation pairs.

Task: estimate geometry class or compatibility score.

Baselines: logistic regression, gradient boosting, MLP, Gaussian process, Bayesian neural net, KAN.

Success condition: improved calibration or generalization in low-observation regimes.

Near-term status: speculative; not core infrastructure.

### Q4: Amplitude/probability estimation

Input: a proposal distribution over candidate geometries plus an oracle for structural validity.

Task: estimate probability mass of valid or constraint-satisfying geometries.

Baselines: Monte Carlo, importance sampling, particle filters, sequential Monte Carlo.

Success condition: meaningful probability estimation with explicit oracle and resource accounting.

Near-term status: long-horizon; probably not first 90 days.

## Quantum integration rule

Do not send a quantum job unless all five conditions hold:

1. the task is one of: kernel comparison, small QUBO/Ising assembly, variational classifier/regressor, or toy amplitude-estimation prototype;
2. input encoding is explicit and compact;
3. a named classical baseline exists;
4. simulator/noise sensitivity is planned before hardware;
5. the result will be logged as diagnostic research evidence, not advantage or production evidence.

## Benchmark ladder

1. **Synthetic latent geometries:** line, cycle, tree, grid, torus-like, hyperbolic graph, branching manifold, cycle-with-branches, stratified spaces, and noisy mixtures. This is the first ground-truth layer.
2. **Toy neural systems:** modular arithmetic, automata, grammar recognition, graph traversal, toy planning, synthetic reasoning.
3. **Small local transformers:** structured prompt families with activation taps and held-out prompt validation.
4. **Larger workbench models:** stable partial-geography extraction and candidate scoring, not full reconstruction claims.
5. **Active tomography:** Horizon selects prompt families to reduce posterior uncertainty faster than random selection.

## Evaluation metrics

- Reconstruction: graph edit distance, spectral distance, geodesic distortion, transition-map consistency, topology signature similarity, persistence-distance proxies, held-out observation likelihood.
- Forecasting: top-k containment, posterior calibration, Brier score, entropy reduction, held-out prompt prediction, uncertainty calibration.
- Coverage: layer, token/time, component, prompt family, intervention, chart overlap density.
- Quantum comparison: sampled energy, sample diversity, calibration delta, runtime, cost, circuit depth, noise sensitivity, improvement over named baseline.
- Scientific usefulness: behavior prediction, causal-intervention relevance, prompt generalization, perturbation stability, hidden-regime detection.

## Execution roadmap

### Phase 0: Formal spine

Deliver OSTER v0 schemas, partial-geography contracts, synthetic hidden-geometry generator, prompt experiment manifest, and reconstruction metric suite. Current implementation covers the OSTER object-model contract, synthetic partial-geography benchmark, reconstruction ladder, and one-step active tomography as synthetic diagnostic evidence only.

Success criterion: generate a hidden synthetic geometry, mask most of it, emit partial observations, and evaluate candidate reconstruction quality.

### Phase 1: Workbench and tomography tap

Deliver model runner interfaces, activation hook contracts, projection operators, OSTER ingestion, run manifests, and provenance tracking.

Success criterion: run structured prompts through an instrumented local model and produce queryable partial-geography records without raw-payload leakage into Git.

### Phase 2: Geometry engine

Deliver chart extraction, neighborhood graphs, trajectory geometry, spectral/topological summaries, and uncertainty estimators.

Success criterion: repeated prompt families produce stable partial geographies with explicit uncertainty and observer-frame metadata.

### Phase 3: Classical reconstruction

Deliver graph assembly baseline, Bayesian/particle posterior, MFKAN local transition estimator, ensemble reconstructor, and held-out validation loop.

Success criterion: synthetic geometries reconstruct above baselines, and model-derived partial geographies produce stable candidate structures.

### Phase 4: Quantum simulator prototypes

Deliver Qiskit Aer simulator harness, quantum-kernel synthetic benchmark, QAOA toy atlas assembly, quantum/classical comparison report, and noise sensitivity.

Success criterion: one quantum method shows measurable diagnostic utility on a constrained benchmark, or the branch is explicitly narrowed/paused.

### Phase 5: Hardware smoke tests

Deliver IBM Runtime wrapper for compact Sampler/Estimator jobs, result logging into OSTER, and hardware-vs-simulator comparison.

Success criterion: hardware results reproduce simulator trends closely enough to justify continued experimentation.

### Phase 6: Closed-loop Horizon integration

Deliver active prompt selection, posterior entropy dashboard, reconstruction-driven experiment planning, and optional quantum forecaster plug-in.

Success criterion: Horizon selects the next prompt experiment based on uncertainty over candidate geometries.

## First executable wedge

The next implementation should not be quantum. The first executable wedge is `OSTER v0 + synthetic partial geography + one-step active tomography`:

1. Define JSON contracts for `ModelSpec`, `PromptSpec`, `TomographyObservation`, `PartialGeography`, `CandidateGeometry`, and `ReconstructionAttempt`.
2. Build a synthetic hidden-geometry fixture for `cycle_with_two_branches`.
3. Emit partial observations by masking patches and adding projection/noise metadata.
4. Build a graph-assembly baseline that ranks five candidates: pure cycle, tree, cycle with one branch, cycle with two branches, grid fragment.
5. Validate held-out observation likelihood and graph/topology distance metrics.
6. Package the result as metadata-only diagnostic evidence.
7. Add a one-step active acquisition policy that chooses the next synthetic observation by expected candidate-entropy reduction and compares actual entropy reduction against a random-action control.

This wedge expresses the full program without requiring model weights, quantum hardware, or interpretability claims. It is now implemented as synthetic diagnostic infrastructure. The next implementation should extend active tomography from one-step selection to multi-step acquisition over richer synthetic hidden geographies, still behind synthetic-only evidence class.

## Risks and controls

| Risk | Control |
| --- | --- |
| Hallucinated geometry from projection artifacts | Synthetic ground truth, null models, projection ablations, destructive controls, held-out validation. |
| Prompt-induced geometry | Multiple prompt families, perturbation groups, prompt-family holdouts, active-vs-random comparison. |
| Quantum overhead or decorative quantum use | Mandatory classical baselines, simulator-first policy, resource accounting, no advantage language. |
| Hardware noise | Noise-model simulation, small circuits, repeated trials, hardware-vs-simulator comparison. |
| Reconstruction overconfidence | Uncertainty fields, provenance, failed reconstruction records, held-out predictive scores. |
| Confusing observability with interpretability | Require prediction/intervention tests before explanation or control claims. |

## Validation path

- Documentation-only changes: `uv run python scripts/validate_stage.py docs`.
- Future code must add explicit commands to [`../validation.md`](../validation.md).
- Any OSTER implementation must include validators that reject raw payload leakage, missing observer frames, missing uncertainty, random row split policies where inappropriate, and claim-upgrade language.

## Rollback

This is a planning artifact. Rollback is deletion of this file and removal of its index link. No executable runtime depends on it.
