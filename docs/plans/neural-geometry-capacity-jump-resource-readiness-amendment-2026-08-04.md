# Capacity-jump resource-readiness amendment and load-calibrator conformance

Date: 2026-08-04  
State: implemented and validated in no-model software scope  
Scientific claim ready: no

## Outcome

The preexecution resource contract now counts only the exact weight
serialization selected by the loader. This removes the observed 410M
alternate-format double count. The former `1.35 * weight bytes + 8 GiB`
available-memory rule is superseded only for resource readiness because it made
the pinned 12B model categorically ineligible on both intended Apple Silicon
hosts despite prior local load feasibility.

The replacement remains fail closed:

- metadata provides only a physical-memory eligibility screen;
- the current command refuses before output, cache, hardware, or child access
  until an authority-bearing real-snapshot byte attestation is implemented and
  bound;
- an instrumented load-only calibration would then require separate explicit
  authority;
- calibration uses one fresh MPS child per pinned model and performs zero
  tokenizer loads, prompt reads, forward passes, or inference;
- the live runner requires the exact passing non-synthetic calibration, same
  host/toolchain/device, same pinned loader-selected files, no worse swap, and
  at least 90 percent of calibrated preload available memory;
- calibration does not consume or authorize the scientific one-shot.

## Frozen evidence boundary

The amendment changes no hypothesis, model or revision, prompt, control, layer,
endpoint, pocket gate, multiplicity rule, or inference method. Historical smoke
manifests were not used to choose a numeric runtime threshold because they do
not contain peak RSS and swap telemetry. No capacity-jump model was loaded and
no model payload was generated while implementing or validating this slice.

## Validation

```sh
uv run pytest \
  tests/test_capacity_jump_resource_readiness.py \
  tests/test_capacity_jump_load_calibration.py \
  tests/test_capacity_jump_runner.py \
  tests/test_capacity_jump_asset_binding.py \
  tests/test_capacity_jump_cell_universe_amendment.py \
  tests/test_capacity_jump_analysis_runner_contract.py \
  tests/test_capacity_jump_preregistration.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-capacity-jump-resource-readiness --repo-root .
uv run ng-validate-capacity-jump-load-calibrator --repo-root .
uv run ng-validate-capacity-jump-runner --repo-root .
uv run python scripts/validate_stage.py capacity-jump-resource-readiness
```

## Next decision

The next possible artifact is a separately authorized real-snapshot
byte-attestation implementation and exact outside-Git package binding. Only
after that gate is reviewed could load-only calibration on the 36 GiB M5 Max be
considered under its own explicit authorization. A passing calibration receipt
would then be reviewed before any independent decision about the capacity-jump
scientific one-shot. Automatic retry is not authorized at either boundary.
