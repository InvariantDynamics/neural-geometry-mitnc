# Security Policy

## Supported Versions

Neural Geometry is pre-release research software (`0.1.x`). Only the latest
revision on `main` is supported.

## Reporting a Vulnerability

Report security issues privately through GitHub's private vulnerability reporting
feature for this repository. Do not include credentials, private source material,
raw model payloads, or personal data in a public issue.

## Security Boundary

- This repository contains offline validation tooling, synthetic controls,
  measurement contracts, and metadata-only reporting utilities.
- It does not provide production model steering, live control planes, or
  safety certification.
- All integration surfaces operate as `VIEW_ONLY` / `NO_AUTHORITY` with
  `Act: DISABLED` unless separately governed outside this repository.
- Proprietary runtimes (`observer-frame-system`, `ofs-runtime`, `Orion-platform`)
  are maintained separately and are out of scope for this repository.
