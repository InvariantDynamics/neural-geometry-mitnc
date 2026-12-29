# Contributing to Neural Geometry

Thank you for contributing to Neural Geometry.

## License Posture (`MITNC-1.1`)

This repository is distributed under the **MIT + No Capture License (`MITNC-1.1`)**
(`SPDX-License-Identifier: LicenseRef-MITNC-1.1`). It is a source-available license,
not an OSI-approved Open Source license.

By submitting a pull request or patch, you confirm that:

1. You hold the rights to submit your contribution under `MITNC-1.1`.
2. Your contribution does not include secrets, credentials, customer data,
   private prompts, raw activation tensors, or downloaded model weights.
3. You are not submitting on behalf of an Excluded Party as defined in Section 2
   of `LICENSE`.

## Local Validation

Install development dependencies with `uv`:

```sh
uv sync --frozen --dev
```

Run the repository-local offline validation suite before opening a pull request:

```sh
uv run python scripts/validate_stage.py docs
uv run python scripts/validate_stage.py no-model-repo-local
uv run ng-validate-project-governance --repo-root .
```

Maintainers with sibling checkouts (`systems-resonance`, `structural-observability`,
`structural-observability-algorithms`, `structural-spectrography`, `neural-observatory`)
may also run the cross-repository suites documented in `docs/validation.md`.

## Evidence & Claim Discipline

- Preserve explicit evidence ceilings (E0–E2 for current program artifacts).
- Do not remove, suppress, or rewrite recorded negative results or failed gates.
- Keep raw prompts, hidden states, logits, tensors, and model weights outside Git.
- Every pull request should state which validation commands were run and what
  evidence class (if any) the change touches.

## Pull Request Checklist

- [ ] Targeted tests and `scripts/validate_stage.py no-model-repo-local` pass.
- [ ] `scripts/validate_stage.py docs` passes (no broken links, secrets, or placeholders).
- [ ] No private local paths (`/Users/...`), internal LAN addresses, or raw payloads added.
- [ ] Claim discipline and negative-result records remain intact.
