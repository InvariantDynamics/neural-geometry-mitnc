# GitHub Hygiene and Private Artifact Policy

## Goal

Define the repository hygiene, private artifact, and external platform rules for Neural Geometry local research work.

## Boundary

This policy covers GitHub repository contents, local generated artifacts, Hugging Face access, Weights & Biases usage, and Synadia/NATS carveouts for this repo. It does not define organization-wide security policy or production runtime access control.

## Non-goals

- Do not store model weights, activation tensors, raw generated outputs, or private customer data in Git.
- Do not store Hugging Face, GitHub, W&B, Synadia, NATS, cloud, or SSH credentials in this repo.
- Do not upload raw activations, private prompts, customer data, or unpublished implementation details to SaaS telemetry by default.
- Do not treat SaaS dashboards as artifacts of record. Repo manifests and checksums remain authoritative.

## Evidence class

This is a **repository governance policy**. It defines required handling rules; it does not claim that GitHub branch protection, secret scanning, or external SaaS controls are configured unless verified separately.

## GitHub repository hygiene

Required local repo posture:

- code, docs, schemas, small fixtures, and tests may be committed;
- generated outputs remain outside Git unless explicitly promoted as small reviewed fixtures;
- every committed experimental artifact must have an evidence class;
- every committed schema or manifest example must avoid real secrets, tokens, private prompts, and customer data;
- pull requests must state validation commands and artifact impact.

Recommended GitHub settings to verify manually:

- private repository visibility unless/until publication is intentional;
- branch protection for `main`;
- required pull request review before merge;
- required status checks for the CI workflow after its first successful remote run;
- GitHub secret scanning enabled;
- push protection enabled;
- Dependabot or equivalent dependency alerts enabled;
- Git LFS disabled unless a specific large-file policy is approved;
- repository rules preventing direct commits to protected branches.

## Private artifact policy

Private artifacts include:

- model weights and GGUF files;
- Hugging Face cache directories;
- MLX cache directories;
- PyTorch/Transformer cache directories;
- raw activations;
- behavior distributions;
- generated model outputs;
- benchmark dumps;
- W&B local run directories;
- local report bundles that include generated figures or tensors;
- private prompts, customer data, or unpublished Horizon/DKM implementation details.

Private artifacts must be stored outside Git. Recommended local root:

```text
~/Research/neural-geometry-lab/
  cache/
  models/
  artifacts/
  runs/
  reports/
```

Each generated artifact intended for later review must have:

- artifact ID;
- schema version;
- frame ID when applicable;
- cluster ID when applicable;
- producer command or script;
- model ID and revision when applicable;
- checksum;
- evidence class;
- storage URI or local path outside Git;
- limitations.

## Hugging Face policy

The Hugging Face Pro account may be used for gated model access and model downloads.

Rules:

- use a read-only token for local research unless write access is required;
- store tokens in 1Password, macOS Keychain, or an equivalent local secret store;
- do not commit `.env`, token files, or CLI credential files;
- use cache directories outside the repo;
- record model repository, revision, tokenizer revision, license status, and checksum in manifests;
- do not mirror gated weights into GitHub.

Recommended environment variables:

```sh
export NG_LAB_ROOT="$HOME/Research/neural-geometry-lab"
export HF_HUB_CACHE="$NG_LAB_ROOT/cache/huggingface/hub"
export TRANSFORMERS_CACHE="$NG_LAB_ROOT/cache/huggingface/transformers"
export MLX_CACHE_DIR="$NG_LAB_ROOT/cache/mlx"
export WANDB_DIR="$NG_LAB_ROOT/cache/wandb"
export WANDB_MODE="offline"
export WANDB_ENTITY="invariant-dynamics"
export WANDB_PROJECT="neural-geometry"
```

Do not override `HF_HOME` after authenticating unless you intentionally re-authenticate into the new `HF_HOME`. Keep credentials outside Git and redirect model caches with `HF_HUB_CACHE`/`TRANSFORMERS_CACHE`.

## Weights & Biases policy

The W&B Pro account may be used for experiment telemetry after local manifests stabilize.

Default posture:

- W&B is optional telemetry, not the artifact of record;
- raw activations, raw prompts, customer data, model weights, and private generated dumps must not be uploaded;
- log scalar metrics, run metadata, artifact IDs, checksums, evidence classes, and links to local/private artifact storage;
- use offline mode for early local debugging when possible;
- review W&B project visibility before syncing;
- do not store W&B API keys in Git.

Allowed W&B data examples:

- Projection Shadow Error / Projection Shadow score scalar summaries;
- topology summary fields;
- run IDs;
- cluster IDs;
- frame IDs;
- checksum strings;
- validation status;
- evidence class;
- local artifact reference labels without raw content.

Blocked W&B data examples:

- `.npy` activation tensors;
- raw model completions from private prompts;
- raw prompt corpora containing private data;
- Hugging Face tokens;
- model weight files;
- private Horizon/DKM implementation details.

## Synadia/NATS carveout

Synadia/NATS carveouts may be used for future eventing, replay, audit, and work-queue integration.

Rules:

- subject names and stream names are not frozen in this repo;
- runtime ownership remains with the Synadia/runtime owners;
- NATS events should reference artifacts by ID, checksum, and storage URI rather than embedding large tensors;
- no live steering or production model-control event path is authorized by this repo;
- access boundaries must separate public reports, internal manifests, raw activations, gate records, and private implementation data.

See [`plans/synadia-nats-handoff.md`](plans/synadia-nats-handoff.md) for architecture requirements.

See [`runbooks/local-lab-environment.md`](runbooks/local-lab-environment.md) for local lab path setup and first model download workflow.

## Pull request checklist

Every PR should answer:

- What evidence class does this change create or modify?
- Does it add code, docs, schemas, fixtures, or generated artifacts?
- Are any model files, activation tensors, credentials, private prompts, or generated dumps included?
- Which validation commands were run?
- Are output paths covered by `.gitignore`?
- Does any W&B, Hugging Face, Synadia, or NATS configuration appear in the diff?
- Does the change imply production steering, safety certification, clinical validity, or H1/H2 validation?

## Rollback

Policy rollback is a Git revert. If a private artifact is accidentally committed, stop work and rotate any exposed credential, remove the artifact from history using an approved process, and document the incident in a private security note outside the public docs.
