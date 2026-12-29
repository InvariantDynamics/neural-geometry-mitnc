# Neural Atlas platform-shell upgrade

Date: 2026-09-01

## Goal

Bring the Neural Atlas into the emerging Horizon platform visual system and
replace its flat bundle landing page with a distinctive observer-workbench
command center.

## Boundary

This slice changes presentation architecture, local navigation, responsive
behavior, and the Overview route. It keeps the same seven routes, four frozen
source-surface snapshots, offline package, exact-regeneration behavior,
metadata-only payload policy, and `VIEW_ONLY` authority.

The Observer Lattice represents interface-route topology. It is not a plot of
measured or inferred neural geometry. Its three lenses change presentation
emphasis only.

## Non-goals

- no new research evidence, coordinates, metrics, rankings, or model output;
- no live acquisition, inference, reconstruction, optimization, or steering;
- no change to source-surface snapshot digests or scientific claim maturity;
- no protected-preview deployment, reviewer access mutation, production
  promotion, or release; and
- no independent accessibility-certification claim.

## Assumptions

- Horizon's compact mode rail, scope bar, dark observatory palette, squared
  panels, and dense evidence posture are the shared platform vocabulary;
- each existing instrument remains useful while its interior is upgraded in a
  later bounded slice; and
- a changed bundle digest invalidates earlier hosted and reviewer evidence
  bindings until new receipts are produced through the existing gates.

## Evidence class

`NEURAL_ATLAS_STATIC_PRODUCT_BUNDLE`

Claim classification remains
`static_product_bundle_not_measurement_model_scientific_or_release_evidence`.

## Implementation slice

1. Add a 56-pixel Horizon mode rail that expands to 224 pixels on hover or
   keyboard focus and becomes a seven-icon bottom dock below 800 pixels.
2. Add a compact scope bar carrying workspace, artifact, observer, split, and
   authority context.
3. Replace the Overview route with an Observer Lattice linking all seven
   screens, a keyboard-accessible table equivalent, and observer/evidence/
   workflow presentation lenses.
4. Add an evidence-posture rail that keeps offline, metadata-only, `VIEW_ONLY`,
   and review-binding-reset states visible.
5. Retain the exact local instrument routes and current instrument interiors.

## Validation path

```sh
uv run pytest tests/test_neural_atlas_bundle.py tests/test_neural_atlas_product_proof.py tests/test_project_governance.py tests/test_validate_stage.py -q
```

Generate the exact package outside Git, then inspect Overview and instrument
routes at 1280-, 1024-, and 390-pixel widths. Confirm keyboard focus, mode-rail
expansion, lens state, hash-route activation, table equivalence, and zero
browser console errors.

## Risks and rollback

The primary risk is a visually impressive route map being mistaken for a
scientific geometry result. The visible claim label, table description,
contract requirement, tests, and `VIEW_ONLY_PRESENTATIONAL_FILTER` lens
authority all fail closed against that interpretation.

The secondary risk is stale external review evidence. This slice explicitly
marks the review binding as requiring a new receipt and performs no deployment
or access mutation.

Rollback is the reversal of the bundle renderer, contract, tests, and this
plan. The frozen source surfaces and research evidence remain unchanged.
