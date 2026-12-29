# Capacity-jump cell-universe amendment

Date: 2026-08-21  
State: implemented in payload-free contract scope  
Scientific claim ready: no

## Goal

Resolve the capacity-jump preregistration's cell-count ambiguity before any
claim-bearing execution. The amendment distinguishes inferential
model-layer-prompt-family cells from the positive and shuffled-control
condition assignments paired within each cell.

## Boundary

The versioned amendment binds the exact current upstream contracts:

- capacity-jump preregistration canonical SHA-256
  `f43ba033668c16c504469ba91993b83333b28349321b50819a7d296bad672931`;
- capacity-jump analysis-and-runner contract canonical SHA-256
  `cc2778a61d88bd582c44501d23c45c32d49a347f4ca8cf5913f5e4f531d12d28`.

It freezes this arithmetic:

- two depth fractions times five prompt families equals 10 inferential cells
  per model;
- two models yield 20 inferential cells total;
- positive and shuffled control are two matched condition assignments within
  each inferential cell, yielding 20 assignments per model and 40 total;
- candidate density uses 10 as each model's denominator;
- the max-statistic family contains all 20 inferential cells.

## Non-goals

This amendment does not change a model, revision, prompt, control, layer,
endpoint, gate threshold, resampling method, resource rule, or scientific
analysis behavior. The guarded runner now binds the amendment and publishes its
identity so the corrected bookkeeping cannot drift silently.
It does not read a model cache or hardware state, load a model, generate a
payload, compute a metric, authorize the capacity one-shot, or reopen Stage 2G.

## Assumptions

- A positive/control pair is one matched inferential hypothesis, not two
  hypotheses.
- The analysis contract's 20-cell family and per-model density denominator of
  10 are the intended inferential semantics.
- The preregistration's 40 standardized condition cells remain correct only as
  a count of condition assignments across both models.

## Evidence class

`PREEXECUTION_CELL_UNIVERSE_CONTRACT_CORRECTION`

This is bookkeeping and interpretation evidence only. It is not a pocket,
capacity effect, model-execution result, or scientific claim.

## Narrow supersession

Only three inconsistent preregistration fields are superseded:

1. `search_budget_contract.identical_cells_per_model`: 20 is replaced by 10
   inferential cells per model.
2. `hypotheses.opportunity_surface_alternative`: the opportunity-surface
   mechanism is not separately identifiable under the frozen equal-denominator
   observer.
3. `interpretation_contract.absolute_count_up_density_and_strength_flat`:
   `opportunity_surface_supported` is replaced by
   `not_separately_identifiable`.

All other upstream fields remain frozen. In particular, the upstream value 40
is retained as the total number of condition assignments, while the analysis
contract's 20-cell max-statistic family and density denominator of 10 are
retained without amendment.

## Opportunity-surface interpretation

Each model has the same fixed denominator of 10 inferential cells. Therefore,
within a model, candidate count and candidate density are deterministic
transforms of one another. Coupled with the frozen whole-residual-vector
observer, this design cannot separately identify an opportunity-surface
mechanism. No outcome from this design may be labeled
`opportunity_surface_supported`.

## Validation path

```sh
uv run pytest tests/test_capacity_jump_cell_universe_amendment.py -q
```

The validator reconstructs the amendment from the two digest-pinned upstream
contracts, rejects upstream drift, rejects result or payload fields, rejects
authority mutation, verifies the exact frozen amendment digest, and reports
that no cache, hardware, model, payload, metric, or one-shot access occurred.

## Risks and rollback

The primary risk is downstream code continuing to treat condition assignments
as inferential cells. Downstream validation binds this amendment before any
execution decision. Rollback requires removing both the four amendment files
and their runner, validation, documentation, and governance bindings as one
coherent change; deleting only the contract would intentionally leave the
runner fail-closed. Because the slice grants no authority and no scientific run
has occurred, rollback has no scientific-execution consequence.

## Next boundary

The only next artifact named here is payload-free validation and governance
wiring. Any cache inspection, hardware read, model load, inference, payload
generation, metric execution, or capacity one-shot remains separately gated.
