# Capacity-Jump Guarded Runner and Synthetic Conformance

Date: 2026-08-04

## Scope and status

This slice implements the guarded Pythia 410M-versus-12B runner and validates
its analysis path with deterministic synthetic activations. It does not load a
model, inspect the model cache, read hardware memory, execute the capacity jump,
or reopen any Stage 2G role. Synthetic output is software-conformance evidence,
not pocket evidence or scientific evidence.

## Guarded live architecture

The live command checks the one-shot authorization flag before output-path,
hardware-memory, model-cache, weight, or model access. It then currently stops
at a second fail-closed gate because no authority-bearing real-snapshot
byte-attestation implementation is bound. If that separate gate is later
implemented and reviewed, the dormant path uses the exact pinned local
snapshots, microbatch one, deterministic evaluation, and one fresh spawned child
process per model in 410M-then-12B order. The child copies only the midpoint and
final hidden-state tensors to CPU float32. It does not retain logits and releases
family activations before continuing.

The parent computes the frozen joint 20-cell max-statistic only after both
children complete. Output is aggregate-only and atomically published outside
Git as exactly:

- `capacity_jump_plan.json`
- `pythia410m_aggregate.json`
- `pythia12b_aggregate.json`
- `capacity_jump_summary.json`
- `capacity_jump_manifest.json`

The manifest binds the analysis, cell-universe, resource, and asset-binding
contracts, runner configuration, exact file set, file sizes, and package-file
SHA-256 values. It does not yet bind real model-asset bytes. A consumed
operational failure publishes the same
five-file shape, retains any completed aggregate cells, records a sanitized
failure stage and code, and forbids automatic retry.

## Resource stops

Available memory is derived from free, inactive, and speculative `vm_stat`
pages. Swap is derived from `sysctl vm.swapusage`. Exact model weight bytes are
summed from the pinned snapshot before loading. A model child starts only when
available memory is at least `ceil(1.35 * weight_bytes) + 8 GiB`.

That original preexecution rule is preserved here as historical contract
context. It is superseded only for resource readiness by the versioned
`neural_geometry_capacity_jump_resource_readiness_amendment_v1` after the
preexecution audit found alternate-format double counting and an impossible
12B threshold. The live runner now requires the exact passing load-only
calibration bound by that amendment; no hypothesis or scientific gate changed.

The runner stops on less than 8 GiB available after model load or before or
after any prompt family, any positive swap delta, a nonzero child exit, or less
than 90 percent post-child memory recovery. The next model cannot begin until
the preceding child has exited and recovery passes.

## Synthetic conformance

The synthetic fixture exercises all two models, two depths, and five matched
families. Its model names are namespaces only. The weak 410M namespace is
constructed to yield no pocket candidates, while the strong 12B namespace is
constructed to recover all ten cells. This tests centered-cosine geometry,
positive-versus-control margins, jackknife pseudovalues, joint max-statistic
adjustment, numeric gates, model aggregation, and capacity classification.

Conformance uses 512 deterministic sign flips to keep the validation path
quick. Live inference remains frozen at 10,000 sign flips with seed 62041. The
synthetic package validator recomputes the package from source fixtures, so
editing a result and rehashing the manifest still fails deterministic replay.

## Claim boundary

The runner can measure a capacity-conditioned 410M-versus-12B difference. It
cannot identify a scaling transition or establish the proposed
opportunity-surface mechanism because both models use the same ten whole-vector
cells. The exploratory shape-error margin is not formal `PSE_v1` or `PS_v1`.
Any live result remains exploratory and requires a separate failure/evidence
review before a stronger claim or follow-on experiment.

## Validation

```sh
uv run pytest \
  tests/test_capacity_jump_runner.py \
  tests/test_capacity_jump_asset_binding.py \
  tests/test_capacity_jump_cell_universe_amendment.py \
  tests/test_capacity_jump_analysis_runner_contract.py \
  tests/test_capacity_jump_preregistration.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-capacity-jump-runner --repo-root .
uv run python scripts/validate_stage.py capacity-jump-runner-conformance
```

An optional deterministic package can be written outside Git without model,
cache, or hardware access:

```sh
uv run ng-build-capacity-jump-synthetic-conformance \
  --repo-root . \
  --output-dir /outside-git/capacity-jump-synthetic-conformance
uv run ng-validate-capacity-jump-runner \
  --repo-root . \
  --package-dir /outside-git/capacity-jump-synthetic-conformance
```

The installed live surface is intentionally dormant in this slice. The command
below documents the exact guarded interface but is not current execution
authority:

```sh
uv run ng-run-capacity-jump \
  --repo-root . \
  --hf-hub-cache /outside-git/huggingface-cache \
  --load-calibration-package-dir /outside-git/capacity-jump-load-calibration \
  --output-dir /outside-git/capacity-jump-live \
  --device mps \
  --authorize-capacity-jump-one-shot
```

Do not invoke that command. It remains blocked until a real-snapshot
byte-attestation implementation and package binding exist, an exact passing
non-synthetic load calibration is reviewed, current memory and swap readiness
are rechecked, and a new separate explicit one-shot authorization is given.
