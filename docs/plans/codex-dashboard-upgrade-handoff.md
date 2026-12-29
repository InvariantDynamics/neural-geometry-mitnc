# Codex Dashboard Upgrade Handoff Plan

## Goal

Hand off the local lab dashboard upgrade to Codex so dashboard work can proceed in parallel with the activation-observer validation pipeline without stepping outside repo claim discipline.

The target is a visually complete, static, metadata-only dashboard that feels like a serious scientific mission-control surface for Neural Geometry Lab runs. It should be polished enough for internal review and investor/research walkthroughs, while making failed gates, missing payloads, missing activation-observer gates, and claim boundaries more visible than success summaries.

## Boundary

In scope for Codex:

- improve the generated static dashboard in `src/neural_geometry/lab_index.py`;
- extend lab indexing for A9/A10 artifacts if not already present when Codex starts:
  - `sno.signature_fidelity_activation_observer_gate.v0`;
  - `sno.signature_fidelity_activation_observer_family_scale_up.v0`;
- add dashboard sections for activation observer gates and family scale-up readiness;
- make the dashboard visually polished with static HTML/CSS/SVG only;
- update `tests/test_lab_index.py` and validation docs for the touched surface.

Out of scope for Codex:

- no raw prompt, activation, tensor, logit, hidden-state, top-token, behavior-row, distance-matrix, metric-array, W&B internals, model-output, or model-weight rendering;
- no hosted service, database, external telemetry, cloud sync, or mutable dashboard server;
- no model inference, retraining, benchmark execution, gate recomputation, or payload reads;
- no product or steering claim upgrades;
- no new frontend framework, bundler, package manager, CDN, or web dependency unless explicitly approved.

## Evidence class

The dashboard remains `metadata_dashboard_not_benchmark_claim`. The upgrade may improve readability, visual completeness, and review utility. It does not validate SNO, topology recovery, DSSM behavior, latent-state recovery, behavior alignment, arithmetic mechanisms, steering, safety, or production readiness.

## Current handoff state

The main thread has implemented or is implementing:

- A9 activation observer gate report/package:
  - `ng-signature-fidelity-activation-observer-gate`;
  - `ng-validate-signature-fidelity-activation-observer-gate`;
  - `ng-signature-fidelity-activation-observer-gate-package`;
  - `ng-validate-signature-fidelity-activation-observer-gate-package`.
- A10a activation observer family scale-up readiness report/package:
  - `ng-signature-fidelity-activation-observer-family-scale-up`;
  - `ng-validate-signature-fidelity-activation-observer-family-scale-up`;
  - `ng-signature-fidelity-activation-observer-family-scale-up-package`;
  - `ng-validate-signature-fidelity-activation-observer-family-scale-up-package`.

Codex should start after those changes are visible in its working tree or after they are committed. If Codex does not see those schema versions, it should first inspect current branch state and ask for the A9/A10a patch or commit before implementing dashboard discovery.

## Visual direction

Use an **instrumented field-lab / neural observatory** aesthetic:

- dark graphite/blue-black base, not generic purple-gradient AI styling;
- high-contrast cyan/amber/red semantic accents:
  - cyan for metadata-ready surfaces;
  - amber for human-review / cache-missing / gate-missing states;
  - red for failed gates and claim blockers;
- visible grid, contour, or field-line motifs using CSS/SVG backgrounds;
- compact but spacious mission-control layout with strong hierarchy;
- typography should feel technical and editorial. Prefer system-safe stacks unless a local font is already available; do not fetch web fonts;
- use inline SVG sparklines/rings/bars generated from metadata counts where useful;
- emphasize failed gates and blockers with persistent visual weight, not hidden badges.

Avoid:

- generic AI SaaS dashboard styling;
- decorative charts detached from data;
- overclaiming green success states;
- animation that distracts from review or changes semantic meaning.

## Required dashboard sections

Codex should preserve existing sections and add or improve these:

1. **Claim Boundary Header**
   - claim classification;
   - evidence class;
   - readiness label;
   - raw-payload exclusion statement;
   - explicit non-claims.

2. **System Status Strip**
   - model count;
   - prompt-set count;
   - payload-run count;
   - benchmark gate report count;
   - failed gate count;
   - activation observer gate count;
   - activation family scale-up report count;
   - blocked model count.

3. **Activation Observer Gate Board**
   - one row per A9 gate report;
   - overall status;
   - passed/failed gate counts;
   - failed gate IDs;
   - source claim class;
   - no raw report payload values beyond scalar metadata.

4. **Family Scale-Up Readiness Board**
   - one row per model in A10a report rows;
   - model key;
   - readiness;
   - gate present;
   - gate passed;
   - scale-up status;
   - blocking reasons;
   - snapshot/cache presence.

5. **Existing Lab Sections, Visually Upgraded**
   - models;
   - payload runs;
   - benchmark gate reports;
   - family diagnostics;
   - behavior diagnostics;
   - smoke reports;
   - MFKAN replay sensitivity packages;
   - activation extraction reports;
   - prompt sets.

6. **Failure Ledger**
   - consolidated list of benchmark gate failures, activation observer gate failures, missing activation observer gates, blocked family scale-up rows, and raw-payload policy status.

## Data/indexing contract

If not already present, add metadata-only index helpers in `lab_index.py`:

- `index_activation_observer_gate(path, payload)` for `sno.signature_fidelity_activation_observer_gate.v0`:
  - path;
  - schema version;
  - claim classification;
  - overall status;
  - overall passed;
  - passed/failed gate counts;
  - failed gate IDs;
  - decision-boundary status.

- `index_activation_observer_family_scale_up(path, payload)` for `sno.signature_fidelity_activation_observer_family_scale_up.v0`:
  - path;
  - schema version;
  - claim classification;
  - model count;
  - ready count;
  - blocked count;
  - status counts;
  - per-model rows with model key, readiness, gate present, gate passed, scale-up status, blocking reasons, snapshot presence.

The index must not copy full source reports if they contain fields that could drift into raw payload surfaces. Summarize scalars and identifiers only.

## Validation requirements

Codex must update tests so the following are true:

- lab index includes A9/A10a summaries when reports are under a scan root;
- dashboard renders activation observer gate failures and family blockers;
- dashboard validator fails if those failures/blockers are missing from rendered HTML;
- dashboard validator still rejects raw-payload markers and claim-upgrade text;
- report package includes the upgraded dashboard and validates;
- model cards either remain unchanged or explicitly show activation observer blockers only if that can be done metadata-safely.

Minimum commands:

```sh
uv run pytest tests/test_lab_index.py -q
uv run pytest -q
uv run ng-validate-prompt-set --all
GIT_MASTER=1 git diff --check
```

If Codex changes only `lab_index.py` and `tests/test_lab_index.py`, it may run the focused test first, but completion requires the full test and prompt-set validation above.

## Codex implementation prompt

Use this prompt for Codex:

```text
You are working in the neural-geometry repo. Implement the dashboard upgrade described in docs/plans/codex-dashboard-upgrade-handoff.md.

Goal: upgrade the static local lab dashboard into a visually complete metadata-only Neural Geometry Lab mission-control surface while preserving claim discipline and raw-payload exclusion.

Scope:
- Modify src/neural_geometry/lab_index.py and tests/test_lab_index.py as needed.
- Add index/dashboard support for activation observer gate reports with schema sno.signature_fidelity_activation_observer_gate.v0.
- Add index/dashboard support for activation observer family scale-up reports with schema sno.signature_fidelity_activation_observer_family_scale_up.v0.
- Improve dashboard_html styling/layout with static HTML/CSS/SVG only. No JS required. No external dependencies, CDN, framework, database, server, or cloud service.
- Keep all content metadata-only.

Hard guardrails:
- Do not render prompt_text, top_tokens, raw_logits, activations, hidden_states, tensors, model_output, behavior rows, metric arrays, W&B internals, model weights, .safetensors paths, .jsonl paths, or final_token_layers payload names.
- Do not claim benchmark evidence, SNO validation, topology recovery, DSSM truth, latent-state recovery, behavior alignment, steering safety, or production readiness.
- Failed gates, missing gates, missing payloads, and blocked scale-up rows must be more visible than success summaries.

Acceptance:
- tests/test_lab_index.py includes fixtures for A9 and A10a reports.
- build_lab_index indexes activation_observer_gates and activation_observer_family_scale_up_reports summaries.
- dashboard_html renders sections named Activation Observer Gates and Family Scale-Up Readiness.
- validate_dashboard_content fails if indexed failed activation observer gates or family blockers are absent from the dashboard.
- uv run pytest tests/test_lab_index.py -q passes.
- uv run pytest -q passes.
- uv run ng-validate-prompt-set --all passes.
- GIT_MASTER=1 git diff --check passes.

Deliver a concise summary of changed files, validation commands, and remaining risks.
```

## Non-goals for Codex aesthetics

Do not make the dashboard look successful by default. A visually polished dashboard in this repo should make uncertainty operationally legible. Failed gates, blocked models, missing artifacts, and claim boundaries are the main visual primitives.

## Rollback

Dashboard upgrade rollback should be a single commit revert. It must not affect A9/A10a report generation, validators, or command registration.
