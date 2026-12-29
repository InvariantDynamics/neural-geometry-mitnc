# Inkling-2-Mini module-tap capture v1 one-shot result review

Date: 2026-12-27 (attempt window `2026-12-28T00:33:03Z` → `2026-12-28T00:51:53Z`)
Disposition: `INKLING2_MODULE_TAP_CAPTURE_V1_ONE_SHOT_PASS_DESCRIPTIVE_ONLY`
Retry disposition: `NO_RETRY_UNDER_MODULE_TAP_V1`
Claim upgrade: `none`

## Executive conclusion

The owner-authorized module-tap one-shot
(`pythia410m-inkling2-mini-module-tap-capture-20261227-v1`) ran once on the
M1 Max and published a valid aggregate-only four-file package
(`inkling2-module-tap-capture-2a7d4f41-a562-4dfd-9c05-f28b7a0745a4`):

- `26` opened G4 v0.4 groups × `145` tap-visits per group = `3,770` cells:
  - `3746` `MEASURED_VECTOR`
  - `24` `ABSTAIN_IDENTICAL_UNIT_STATES` (the `visit_entry` tap at visit 0
    for the 24 groups whose structure units share the same final-token
    template tuple)
  - `52` `NOT_APPLICABLE_FINAL_READOUT` (`post_attention` and `post_mlp` at
    visit 48 for all 26 groups)
- Repeated-forward determinism across all 145 tap-visits:
  `max_absolute_difference = 0.0`.
- No prompt text, hidden states, logits, or weights were persisted.
- The package validates on the M5 Max (`valid: true`, `capture_complete: true`,
  `authorization_consumed: true`, `replication_opened: false`,
  `scientific_claim_ready: false`).
- The module-tap diagnostics were computed on the M5 Max and validate:
  `cross_tap_identity_check.identical = true`,
  `max_absolute_difference = 0.0` over the 45 continuing visits.

The authorization is consumed and the module-tap v1 protocol may not be
retried. All diagnostics are descriptive (`diagnostic_only: true`,
`claim_upgrade: false`, `gate_effect: "none"`) and add no scientific claim
beyond the preserved exact finite-roster Inkling E2 result.

## Exact source binding

| Field | Frozen value |
| --- | --- |
| One-shot run ID | `pythia410m-inkling2-mini-module-tap-capture-20261227-v1` |
| Capture package ID | `inkling2-module-tap-capture-2a7d4f41-a562-4dfd-9c05-f28b7a0745a4` |
| Capture protocol | `neural_geometry_inkling2_module_tap_capture_protocol_v1` |
| Protocol canonical SHA-256 | `1e466733503acb4db7656e1901cbea90aba3f68f92f5a0df0b5454132b803b77` |
| Protocol file SHA-256 | `af492ecb6b344f59e7203622403af6299a368812f08409937a24667a139f7781` |
| Model | `Inkling-2-Mini-oQ4e-mtp`, 15 checkpoint files, `16,873,811,514` bytes, all digests verified |
| Host / runtime | local Apple M1 Max host, Apple M1 Max, 32 GiB, macOS 26.2; Python `3.11.18`, oMLX `0.8.9`, MLX `0.32.5` |
| Attempt window | `2026-12-28T00:33:03.454297Z` → `2026-12-28T00:51:53.044677Z` |
| Timings | model load `4.259 s`; determinism `1.869 s`; generation `130.084 s`; 741 prompts; 12,771 active tokens |
| Attempt receipt SHA-256 | `71cfade83a4f7f159d87b986487daf8c62d2fcac2e75a11c4c331f644e72e9b0` |
| Run log SHA-256 | `fee8142f785dca766067614564971bc037fd97f5c6ac25fd1ae5ff9b0ddf95cd` |
| Diagnostics SHA-256 | `950daefe746ca6e572e278c1c1ac0b15b15cdcdf3a426edcfadd58b9744c1068` |

Exact command run on the M1 Max:

```sh
cd ~/neural-geometry-lab/code/neural-geometry
env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE PYTHONPATH=src \
  /opt/homebrew/Cellar/omlx/0.8.9/libexec/bin/python3.11 \
  -m neural_geometry.inkling2_module_tap_capture \
  --repo-root . \
  --protocol protocols/measurement_contracts/neural_geometry_inkling2_module_tap_capture_protocol_v1.json \
  --model-dir ~/.omlx/models/Inkling-2-Mini-oQ4e-mtp \
  --output-dir ~/neural-geometry-lab/runs/2026-12-27-inkling2-module-tap-capture/package \
  --attempt-receipt ~/neural-geometry-lab/runs/2026-12-27-inkling2-module-tap-capture/attempt-receipt.json \
  --failure-receipt ~/neural-geometry-lab/runs/2026-12-27-inkling2-module-tap-capture/failure-receipt.json \
  --authorize-inkling2-module-tap-capture-one-shot
```

The oMLX server model was unloaded before the capture and reloaded afterwards;
`/health` returned `loaded_count: 1`.

## Package files

| File | Bytes | SHA-256 |
| --- | ---: | --- |
| `inkling2_module_tap_capture_plan.json` | 5,484 | `43c6c86840250ee8ce36f0b5c7d5f9b53ed76d6827bc917f09f4458783edbd34` |
| `inkling2_module_tap_capture_vectors.jsonl` | 521,481 | `0e34da04755f4095acab138d71c398b629947c23288ac8501a6e16cdcfc481de` |
| `inkling2_module_tap_capture_summary.json` | 1,443 | `bada988b2aa93fedcb7db21ed557057f817117673265aa68257a890144a3be9c` |
| `inkling2_module_tap_capture_manifest.json` | 2,455 | `55510c9cf4d1cf21e3674dcb32e55a793d82cfc4bb5caee58ad9fa611d458e9e` |

- M1 Max originals:
  `~/neural-geometry-lab/runs/2026-12-27-inkling2-module-tap-capture/`
- M5 Max copies:
  `$NG_LAB_ROOT/reports/2026-12-27-inkling2-module-tap-capture/`
  (package, `attempt-receipt.json`, `run.log`,
  `inkling2_module_tap_diagnostics.json`).

## Captured package summary

```json
{
  "abstained_vector_count": 24,
  "analysis_performed": false,
  "atlas_admission_established": false,
  "authorization_consumed": true,
  "capture_complete": true,
  "claim_classification": "full_model_capture_metadata_only_no_scientific_claim",
  "evidence_stage": "E1",
  "group_count": 26,
  "measured_vector_count": 3746,
  "model_id": "Inkling-2-Mini-oQ4e-mtp",
  "not_applicable_count": 52,
  "one_shot_run_id": "pythia410m-inkling2-mini-module-tap-capture-20261227-v1",
  "package_id": "inkling2-module-tap-capture-2a7d4f41-a562-4dfd-9c05-f28b7a0745a4",
  "replication_opened": false,
  "retry_under_same_protocol_authorized": false,
  "scientific_claim_ready": false,
  "tap_ids": ["visit_entry", "post_attention", "post_mlp"],
  "tap_visit_count_per_group": 145,
  "vector_status_counts": {
    "ABSTAIN_IDENTICAL_UNIT_STATES": 24,
    "MEASURED_VECTOR": 3746,
    "NOT_APPLICABLE_FINAL_READOUT": 52
  },
  "visit_state_count": 49
}
```

## Diagnostics results (descriptive only)

Command on the M5 Max:

```sh
uv run ng-diagnose-inkling2-module-taps \
  --repo-root . \
  --package-dir ~/Research/neural-geometry-lab/reports/2026-12-27-inkling2-module-tap-capture/package \
  --output ~/Research/neural-geometry-lab/reports/2026-12-27-inkling2-module-tap-capture/inkling2_module_tap_diagnostics.json
```

### Wiring invariant

- `cross_tap_identity_check`: `post_mlp(v) == visit_entry(v+1)` over the `45`
  continuing visits (`0..16`, `18..28`, `30..46`; visits `17`, `29`, `47`
  excluded): `status: MEASURED`, `identical: true`,
  `max_absolute_difference: 0.0`.
- `identical_prelude_check` (visits `6`, `18`, `30`):
  - `visit_entry`: `identical: true`, `max_absolute_difference: 0.0` (26 groups)
  - `post_attention`: `identical: false`, `max_absolute_difference:
    0.8501596192737084` (26 groups)
  - `post_mlp`: `identical: false`, `max_absolute_difference:
    0.4948870134729888` (26 groups)

  This is expected: visits 6/18/30 share the same entry state, but pass 1 and
  pass 2 run with loop messages and different block context, so their
  post-attention and post-MLP states differ.

### Attention vs MLP transitions

Summaries over visits `1..47` where every visit has 26 usable groups
(`mean_vector_rmse` averaged equally over visits; native formal-v1 units, not
normalized):

| Visit set | Visits | Attention transition mean | MLP transition mean | Whole-layer mean |
| --- | ---: | ---: | ---: | ---: |
| All visits `1..47` | 47 | `0.044182` | `0.043466` | `0.058180` |
| Prelude `1..5` | 5 | `0.042632` | `0.048085` | `0.063936` |
| Loop core (36 visits) | 36 | `0.041525` | `0.042794` | `0.054595` |
| Coda `42..47` | 6 | `0.061412` | `0.043651` | `0.074893` |
| Sliding-window (full coverage) | 39 | `0.048338` | `0.045022` | `0.061384` |
| Full-attention | 8 | `0.023920` | `0.035882` | `0.042561` |

- Across visits `1..47`, the attention transition exceeds the MLP transition
  on `18` visits and the MLP transition exceeds attention on `29` visits.
- Visit `0` is partial: `visit_entry` is measured for only 2 groups (the two
  answer-bearing `months_offset_addition_multitemplate_answered*` groups),
  while `post_attention` and `post_mlp` are measured for all 26 groups.
  `visit_entry → post_attention` at visit 0 is `0.282837` (2 usable groups) and
  `post_attention → post_mlp` is `0.083313` (26 usable groups).
- The sliding-window vs full-attention contrast is architectural only: the
  frozen roster prompts are `6..51` tokens (mean `17.235`), far below the
  `1024`-token sliding window, so the window never truncates.

### Loop-pass transitions (mean over 12 loop-core layers)

| Tap | pass 0→1 | pass 1→2 | pass 0→2 |
| --- | ---: | ---: | ---: |
| `visit_entry` | `0.079307` | `0.088333` | `0.108667` |
| `post_attention` | `0.085360` | `0.088455` | `0.110387` |
| `post_mlp` | `0.086480` | `0.095252` | `0.116392` |

- All 12 loop-core layers × 3 taps × 3 pass pairs were measured with full
  `26`-group coverage.
- For layer 6 (`visit_entry` identical across passes), the post-attention and
  post-MLP transitions are still nonzero: `post_attention` mean RMS
  `0.115682 / 0.097533 / 0.134185` for `0→1 / 1→2 / 0→2`, and `post_mlp`
  `0.104127 / 0.108270 / 0.110760`.

### What this supports

- The runtime overlay and capture wiring are verified end to end: the
  `post_mlp(v) == visit_entry(v+1)` identity holds exactly on all 45
  continuing visits and the `visit_entry` prelude identity holds exactly at
  visits `6/18/30`.
- The post-attention and post-MLP states are distinct observer points on the
  real model: every one of the 48 layer visits has 26 usable groups for both
  transitions, and the MLP transition dominates on more visits than the
  attention transition (`29` vs `18`), while the aggregate means are close.
- Attention-kind and block-role contrasts are computable, with the explicit
  sliding-window-inactive caveat above.

### What this does not establish

- No mechanism, causal attribution to attention/MLP/experts/neurons, or
  neuron-basis claim. The taps observe residual states at module boundaries;
  they do not observe individual heads or neurons.
- No cross-model transfer, fresh-prompt generalization, replication (the four
  `letters` groups remain sealed), scaling, allometry, resonance, measured
  operational savings, atlas admission, or product readiness.
- No claim that the sliding-window vs full-attention difference reflects
  long-range sparsity: the prompt roster never uses more than 51 tokens.

### Contract text note

The frozen protocol's `claims_not_supported` list (copied into the capture
manifest) contains the pre-execution sentence "No Inkling-2-Mini module-tap
capture has been executed under this protocol." That sentence described the
protocol state at freeze time; the executed package, attempt receipt, run log,
and this review are the authoritative record. A successor protocol should use
timeless wording for this field.

## Validation boundary

Routine repository validation uses a fake layer class only and never loads the
model. The single authorized module-tap execution on the M1 Max produced the
preserved package; it was validated on the M5 Max without model access.

- `uv run ng-run-inkling2-module-tap-capture --repo-root . --validate-package ~/Research/neural-geometry-lab/reports/2026-12-27-inkling2-module-tap-capture/package`
  → `valid: true`
- Diagnostics were regenerated with the full-coverage attention-kind filter;
  `validate_module_tap_diagnostics` passed as part of the CLI path.
