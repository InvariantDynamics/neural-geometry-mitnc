# System Resonance G5 scientific producer entrypoint v0.1

Date: 2026-08-02

> 2026-12-25 successor note — The v0.4 one-shot
> (`pythia410m-g5-localization-20261224-v0.4`) was consumed and failed after
> authorization consumption on distance-unit pair-count validation; retry under
> v0.4 is forbidden. The producer now binds the v0.5 design preregistration
> (`83f8e24f...`), the blocked Systems Resonance v0.5 consumer execution
> binding, and a future armed
> `neural-reducibility-localization-execution.v0.5` protocol. The v0.4 design
> and execution texts below remain the historical design record and are not
> retry authority.

## Goal

Implement the missing Neural Geometry model-capable producer surface for the
frozen System Resonance G5 localization design, while proving its guards,
record semantics, shared evaluator, failure behavior, and atomic package
contract without loading the Pythia model.

## Boundary

The entrypoint accepts only the v0.4 design preregistration
(`85ccae42...`), the blocked Systems Resonance consumer execution binding v0.4
(`d9563ad5...`) as its readiness predecessor, a future armed
`neural-reducibility-localization-execution.v0.4` protocol, and matching
preflight receipt. The retired v0.2 design and v0.3 readiness protocols are
rejected. It must use the already conformed G5 replay, observer, fixed-map,
control, classification, and cost kernels. A future authorized execution would
produce exactly 234 cell-by-group records over nine cells and the 26 opened G4
v0.4 groups, while keeping the four sealed letters-family replication groups
sealed. The forward pass omits any 2D `position_ids` override so layer-12/24
anchor parity against G4 v0.4 holds at `0.00e+00`.

Before deserialization, the command must verify clean exact merged producer and
consumer revisions, source-file hashes, predecessor protocol hashes, the
complete cached-model attestation, absent outside-Git output and receipt paths,
and the one-shot authorization. It then writes the attempt receipt before
calling the model loader. Package publication is manifest-last, no-overwrite,
and atomic.

## Non-goals

- Do not authorize or execute the G5 measurement in this slice.
- Do not access the Hugging Face cache, load weights, instantiate the real
  tokenizer, or read neural-lab payloads during implementation validation.
- Do not refit the G4 map, coefficients, penalty, or normalizers.
- Do not open replication, admit an atlas record, evaluate resonance episodes,
  or change a product repository.
- Do not claim fresh-prompt generalization, scaling, allometry, mechanism,
  operational savings, global reducibility, or system resonance.

## Assumptions

- The v0.2 G5 design is permanently retired; the v0.4 G5 design and retained G4 v0.4 reference artifacts remain immutable.
- The existing Pythia 410M eight-file attestation is the byte-identity anchor;
  an authorized execution must revalidate the live bytes before model load.
- Systems Resonance owns the future independent package validator, v0.4
  execution protocol, final preflight, and explicit authorization record.
- Scientific cell findings remain independent; a negative neighboring cell
  does not nullify the retained G4 candidate or imply global irreducibility.

## Evidence class

E1 software instrumentation only. The tests use a deterministic fake
Pythia-shaped runtime to exercise the real 234-record generation and package
path, plus a tiny GPT-NeoX zero-drift forward/replay parity check. They do not
create neural or localization evidence.

## Validation path

```sh
uv run pytest \
  tests/test_system_resonance_g5_execution.py \
  tests/test_system_resonance_g5_localization.py -q
uv run python scripts/validate_stage.py no-model
uv run ng-validate-project-governance --repo-root .
git diff --check
```

The future package-only replay command is intentionally unusable until Systems
Resonance commits the v0.4 protocol and an authorized run produces a package:

```sh
uv run ng-validate-system-resonance-g5-localization-package \
  --consumer-repo-root ../systems-resonance \
  --protocol ../systems-resonance/protocols/neural-geometry-pythia410m-g5-fixed-map-localization-execution.v0.4.json \
  --design-protocol ../systems-resonance/protocols/neural-geometry-pythia410m-g5-fixed-map-localization-preregistration.v0.4.json \
  --package-dir /outside-git/g5-scientific-v0.4/package
```

## Risks and rollback

- The future v0.4 consumer contract may expose a mismatch in source bindings,
  receipt fields, or independent numeric replay. Resolve that with a reviewed
  protocol or producer version change; do not weaken the guard at runtime.
- A model-loader failure after the attempt receipt consumes the authorization
  and creates a failure receipt. It is not retry permission.
- A valid package can contain partial, null, negative, heterogeneous, or
  control-equivalent cells. Preserve all records and classifications.
- Rollback is removal of the unexecuted command and E1 code before any v0.4
  authorization. Once an attempt receipt exists, rollback cannot erase or
  restore the consumed scientific attempt.
