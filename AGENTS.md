# Neural Geometry Contributor Guide

This repository hosts the public research contracts, validation tooling, synthetic controls, and diagnostic reporting code for **Structural Neural Observability (SNO)**.

## License

All original code, prose, documentation, contracts, and benchmarks in this repository are licensed under the **MIT + No Capture License (`MITNC-1.1`)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.1`). See [`LICENSE`](LICENSE) and [`NOTICE`](NOTICE).

## Operating Rules

- Preserve claim discipline. Separate implemented fact, research hypothesis, external anchor, product plan, and speculation.
- Preserve explicit evidence ceilings (E0–E2 for current program artifacts). Do not upgrade claims beyond what a validator establishes.
- Do not delete, suppress, or rewrite recorded negative results or failed gates.
- Treat every visualization as an observer frame, not as ground truth.
- Treat every steering or control proposal as analysis-only until separately gated.
- Never commit secrets, credentials, customer data, raw prompts, activation tensors, logits, distance matrices, or model weights. Use `NG_LAB_ROOT` outside Git for local lab artifacts.
- Never invoke one-shot `--authorize-*` execution commands on consumed splits.

## Required Validation

Before opening a pull request or reporting completion:

```sh
uv sync --frozen --dev
uv run python scripts/validate_stage.py docs
uv run python scripts/validate_stage.py no-model-repo-local
uv run ng-validate-project-governance --repo-root .
```

See [`docs/validation.md`](docs/validation.md) for the complete command ledger and [`CONTRIBUTING.md`](CONTRIBUTING.md) for contribution guidelines.

## Boundary

Proprietary runtime repositories (`observer-frame-system`, `ofs-runtime`, `Orion-platform`) are maintained separately and are not included in this repository.
