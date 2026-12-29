# Capacity-Jump Analysis and Runner Contract

## Outcome

The 410M-versus-12B experiment now has exact payload-free measurement,
inference, workload, process-isolation, resource-stop, and output contracts.
This artifact does not implement or authorize the model runner.

## Exact observer and control

For every frozen model, layer, prompt family, and template, the measured object
is the final non-padding-token residual-stream vector. Vectors are centered over
the structure labels within one template and L2-normalized; pairwise cosine
distance is the only allowed observer distance.

The committed positive and shuffled-control fixtures have identical prompt
text, templates, labels, and order. They differ only in structural-index
assignment. The future runner therefore performs one forward pass and evaluates
that activation geometry against both assignments. This produces 174 forward
prompts per model rather than 348 while retaining 348 condition evaluations per
model.

## Exact endpoints

Each template produces two continuous contrasts:

- distance-rank margin: positive Spearman correlation minus shuffled-control
  Spearman correlation;
- projection-shape-error margin: shuffled-control error minus positive error.

The shape error uses a least-squares scale fit and relative distance error. It
is explicitly exploratory and must never be presented as formal `PSE_v1` or
`PS_v1`, because its scale is fitted on the evaluated template.

Cell-level endpoints are template means plus a persistence margin defined as
the smaller of the type-7 lower quartiles of the two template-level contrasts.

## Pocket-candidate gate

A model-layer-family cell passes only when all conditions hold:

| Condition | Gate |
|---|---:|
| Mean distance-rank margin | at least 0.10 |
| Mean projection-shape-error margin | at least 0.05 |
| Cross-template persistence margin | at least 0.025 |
| Templates positive on both margins | at least 75% |
| Max-stat adjusted one-sided p-value | at most 0.05 |

Inference uses leave-one-structure-label-out jackknife pseudovalues for each
matched positive/control prompt-template-label pair. A shared deterministic
sign map preserves matching across models and layers. Ten thousand sign-flip
resamples with seed 62041 control the family-wise maximum across all 20 cells.

## Capacity interpretation

The capacity-conditioned signal gate requires a 12B-minus-410M candidate-density
difference of at least 0.20, candidates in at least two 12B prompt families and
both 12B depths, a median rank-margin difference of at least 0.10, and a median
shape-margin difference of at least 0.05.

The experiment can detect a capacity-conditioned difference. It cannot identify
the mechanism as “more opportunity surface”: both models have ten whole-vector
cells, so candidate count and cell-normalized density are mathematically linked.
A feature-level assay would be required to distinguish that mechanism.

## Future runner boundary

The future architecture is a parent orchestrator with one fresh child process
per model, executed sequentially. Microbatch size is one. Only selected layers
are copied to CPU float32; logits and raw activations are not persisted. The
child must exit and memory must recover before the next model begins.

The preflight will derive available memory from `vm_stat`, swap from
`sysctl vm.swapusage`, and exact model-weight bytes from the pinned local
snapshot without loading it. It aborts on any positive swap delta, less than
8 GiB available at runtime, failed 90-percent memory recovery, or surviving
child process. Failure receipts are preserved and automatic retry is forbidden.

## Validation

```sh
uv run pytest \
  tests/test_capacity_jump_analysis_runner_contract.py \
  tests/test_capacity_jump_preregistration.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-capacity-jump-analysis-runner-contract \
  --repo-root . \
  --contract protocols/measurement_contracts/neural_geometry_capacity_jump_analysis_runner_contract_v1.json \
  --preregistration protocols/measurement_contracts/neural_geometry_capacity_jump_preregistration_v1.json \
  --model-registry protocols/models/small_causal_lms_v0.json
uv run python scripts/validate_stage.py capacity-jump-analysis-runner-contract
```

The next allowable slice is guarded runner implementation with synthetic-only
conformance. Model execution remains blocked until that implementation validates
and receives a separate one-shot authorization.
