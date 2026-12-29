# Local Lab Environment

## Goal

Define the local machine boundary between the Git repository and generated Neural Geometry lab state.

## Boundary

This runbook covers local model downloads, caches, generated experiment artifacts, and run outputs on this workstation. It does not define cloud storage, production runtime paths, or organization-wide credential policy.

## Non-goals

- Do not store Hugging Face tokens, W&B keys, Synadia credentials, model weights, raw activations, or generated dumps in Git.
- Do not treat locally generated reports as research evidence until they have manifests, checksums, frame metadata, and validation records.
- Do not use this local lab path as a production runtime path.

## Canonical paths

The Git repository is the source/control/docs root:

```text
./
```

The local lab root is outside Git:

```text
$NG_LAB_ROOT/
```

Expected local lab structure:

```text
neural-geometry-lab/
  cache/
    huggingface/
      hub/
      transformers/
    mlx/
    wandb/
  models/
  artifacts/
    activations/
    behavior/
    projections/
    topology/
    gates/
  runs/
  reports/
    generated/
```

## Environment setup

From the repository root:

```sh
source scripts/env-neural-geometry.sh
```

The script sets non-secret local path variables and creates missing directories. It does not set tokens.

Important variables:

```sh
NG_LAB_ROOT="$HOME/Research/neural-geometry-lab"
NG_HF_CACHE_ROOT="$NG_LAB_ROOT/cache/huggingface"
HF_HUB_CACHE="$NG_LAB_ROOT/cache/huggingface/hub"
TRANSFORMERS_CACHE="$NG_LAB_ROOT/cache/huggingface/transformers"
MLX_CACHE_DIR="$NG_LAB_ROOT/cache/mlx"
NG_MODEL_ROOT="$NG_LAB_ROOT/models"
NG_ARTIFACT_ROOT="$NG_LAB_ROOT/artifacts"
NG_RUN_ROOT="$NG_LAB_ROOT/runs"
NG_REPORT_ROOT="$NG_LAB_ROOT/reports"
WANDB_DIR="$NG_LAB_ROOT/cache/wandb"
WANDB_MODE="offline"
WANDB_ENTITY="invariant-dynamics"
WANDB_PROJECT="neural-geometry"
```

The helper intentionally does **not** override `HF_HOME` by default. Hugging Face CLI credentials are commonly stored under the CLI's existing `HF_HOME`; moving `HF_HOME` after login can make `hf auth whoami` appear logged out. Model and transformer caches are still redirected through `HF_HUB_CACHE` and `TRANSFORMERS_CACHE`.

The helper defaults W&B to offline mode so local experiments do not sync raw or accidental data by default. Override intentionally when syncing reviewed scalar telemetry:

```sh
export WANDB_MODE=online
```

W&B CLI authentication is stored outside the repo. Current confirmed account:

```text
user: zacnickens
entity: invariant-dynamics
base_url: https://api.wandb.ai
credential source: ~/.netrc
```

## First local model set

Use small public models first so cache behavior, hidden-state extraction, and artifact contracts can be validated before gated or larger models.

Initial downloads:

- `openai-community/gpt2` — GPT-2 small baseline for early hidden-state extraction smoke tests.
- `distilbert/distilgpt2` — smaller GPT-2-family baseline for fast iteration and cache validation.

Verified local snapshots on 2026-05-15:

| Model | Snapshot revision | Cache location |
| --- | --- | --- |
| `openai-community/gpt2` | `607a30d783dfa663caf39e06633721c8d4cfcd7e` | `$HF_HUB_CACHE/models--openai-community--gpt2/snapshots/607a30d783dfa663caf39e06633721c8d4cfcd7e` |
| `distilbert/distilgpt2` | `2290a62682d06624634c1f46a6ad5be0f47f38aa` | `$HF_HUB_CACHE/models--distilbert--distilgpt2/snapshots/2290a62682d06624634c1f46a6ad5be0f47f38aa` |

The local model registry is:

```text
protocols/models/small_causal_lms_v0.json
```

It defines stable model keys, pinned revisions, default layer sets, runner compatibility metadata, and plan-only access boundaries:

| Model key | Model ID | Default layers | Status |
| --- | --- | --- | --- |
| `gpt2` | `openai-community/gpt2` | `0,6,12` | Small smoke baseline |
| `distilgpt2` | `distilbert/distilgpt2` | `0,3,6` | Small smoke baseline |
| `pythia70m` / `pythia160m` / `pythia410m` | `EleutherAI/*-deduped` | model-specific | Architecture-portability smoke baselines |
| `pythia1b` / `pythia1_4b` / `pythia2_8b` / `pythia6_9b` / `pythia12b` | `EleutherAI/*-deduped` | midpoint/final hidden-state tensors | Scale-up candidates; run preflight before execution |
| `llama4_scout_17b_16e_instruct` | `meta-llama/Llama-4-Scout-17B-16E-Instruct` | `24,48` pending local config verification | Gated multimodal plan-only target; not compatible with current cyclic runner |

Before running any larger model, build the metadata-only ladder plan:

```sh
uv run ng-plan-model-ladder --repo-root . --output /tmp/ng-model-ladder-plan.json
uv run ng-plan-model-execution --repo-root . --model-key pythia1b --output /tmp/ng-model-execution-plan-pythia1b.json
```

The ladder command checks registry shape, current runner compatibility, and whether the pinned Hugging Face snapshot directory exists. The execution-plan command emits the ordered download-if-needed, smoke, suite-spec, suite-summary, report-package, and validation commands for one compatible model key. Neither command runs inference or validates memory/device feasibility.

For a larger Pythia candidate, generate the grouped-letter positive/control smoke-suite spec from the registry rather than hand-editing JSON:

```sh
uv run ng-build-smoke-suite-spec --repo-root . --model-key pythia1b --output /tmp/letters_multitemplate_pythia1b_v0.json
uv run ng-validate-smoke-suite-spec --suite-spec /tmp/letters_multitemplate_pythia1b_v0.json
```

The builder rejects gated or plan-only multimodal entries such as Llama 4 Scout because the current smoke runner uses `AutoModelForCausalLM`.

Download commands after sourcing the environment:

```sh
hf download openai-community/gpt2
hf download distilbert/distilgpt2
```

If the CLI was authenticated before the lab root existed, prefer explicit cache placement for downloads:

```sh
hf download openai-community/gpt2 --cache-dir "$HF_HUB_CACHE"
hf download distilbert/distilgpt2 --cache-dir "$HF_HUB_CACHE"
```

## Cluster manifest check

Before treating any cluster assignment as a supported validation artifact, run the manifest validator against a fixture or generated manifest:

```sh
uv run ng-validate-cluster-manifest tests/fixtures/cluster_manifests/valid_weekday_cluster_v0.json
```

The validator checks the `sno.cluster_manifest.v0` envelope, stable cluster IDs derived from concept/exemplar/template/seed/model/frame semantics, split roles, prompt-ID uniqueness, safe prompt-ID syntax, artifact checksum shape, summary-only artifact kinds, and statistical metadata. It rejects unknown manifest fields and recursively rejects prompt, activation, tensor, or hidden-state payload keys. Confirmatory statistical metadata must not use `prompt`, `prompt_id`, or `individual_prompt` as the clustering unit. The schema mirror is [`protocols/cluster_manifest_schema.json`](../../protocols/cluster_manifest_schema.json), while the Python validator remains the executable source of truth.

## Synthetic fixture check

Before expanding model work, verify the deterministic synthetic fixture path:

```sh
uv run ng-synthetic-fixture --fixture circle --count 8
uv run ng-synthetic-fixture --fixture line --count 8
uv run ng-synthetic-fixture --fixture tree --count 7
uv run ng-synthetic-fixture --fixture destructive_projection --count 8
uv run ng-synthetic-metric-report --fixture circle --count 8
uv run ng-synthetic-metric-report --fixture line --count 8
uv run ng-synthetic-metric-report --fixture tree --count 7
uv run ng-synthetic-metric-report --fixture destructive_projection --count 8
uv run ng-synthetic-topology-report --fixture circle --count 8
uv run ng-synthetic-topology-report --fixture line --count 8
uv run ng-synthetic-topology-report --fixture tree --count 7
uv run ng-synthetic-topology-report --fixture destructive_projection --count 8
uv run ng-synthetic-topology-summary
uv run ng-synthetic-experiment-summary
uv run ng-synthetic-sensitivity-summary
uv run ng-synthetic-report-package --output-dir /tmp/ng-synthetic-report-package
uv run ng-validate-report-package --report-dir /tmp/ng-synthetic-report-package
uv run ng-synthetic-topology-report-package --output-dir /tmp/ng-synthetic-topology-report-package
uv run ng-validate-topology-report-package --report-dir /tmp/ng-synthetic-topology-report-package
uv run ng-synthetic-sensitivity-report-package --output-dir /tmp/ng-synthetic-sensitivity-report-package
uv run ng-validate-sensitivity-report-package --report-dir /tmp/ng-synthetic-sensitivity-report-package
```

These reports use unitless 2D synthetic coordinates and graph-distance expectations for circle, line, tree, and destructive-projection controls. The metric reports compute scale-fitted Projection Shadow Error over synthetic fixture distances, with the destructive projection expected to fail the synthetic gate. The topology reports compute deterministic threshold-graph signatures and expect the destructive projection to fail the topology signature gate. The synthetic experiment summary aggregates the metric positive/control split into one machine-readable gate, and the sensitivity summary repeats the same expectation across declared counts and seeds with condition-level rows. The report-package commands render matching `report.json` and `report.md` files, and the validators reject incomplete, aggregate-only, or claim-unsafe packages. They are synthetic metric and topology-adapter sanity checks only; they do not validate model internals, Projection Shadow Error or Projection Shadow score on activations, persistent homology, H1/H2, topology recovery, or steering.

## First smoke command

After sourcing the environment and downloading GPT-2, run the first prompt-set-aware structure smoke checks:

```sh
uv run ng-smoke-gpt2 --model-key gpt2 --prompt-set weekdays_v0 --structure-report
uv run ng-smoke-gpt2 --model-key gpt2 --prompt-set weekdays_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key distilgpt2 --prompt-set weekdays_v0 --structure-report
uv run ng-smoke-gpt2 --model-key distilgpt2 --prompt-set weekdays_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key gpt2 --prompt-set months_v0 --structure-report
uv run ng-smoke-gpt2 --model-key gpt2 --prompt-set months_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key distilgpt2 --prompt-set months_v0 --structure-report
uv run ng-smoke-gpt2 --model-key distilgpt2 --prompt-set months_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key gpt2 --prompt-set letters_v0 --structure-report
uv run ng-smoke-gpt2 --model-key gpt2 --prompt-set letters_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key distilgpt2 --prompt-set letters_v0 --structure-report
uv run ng-smoke-gpt2 --model-key distilgpt2 --prompt-set letters_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key gpt2 --prompt-set letters_multitemplate_v0 --structure-report
uv run ng-smoke-gpt2 --model-key gpt2 --prompt-set letters_multitemplate_shuffled_labels_v0 --structure-report
uv run ng-smoke-gpt2 --model-key distilgpt2 --prompt-set letters_multitemplate_v0 --structure-report
uv run ng-smoke-gpt2 --model-key distilgpt2 --prompt-set letters_multitemplate_shuffled_labels_v0 --structure-report
uv run ng-validate-prompt-set --all
uv run ng-validate-smoke-suite-spec --suite-spec protocols/smoke_suites/letters_multitemplate_v0.json
uv run ng-smoke-suite-summary --suite-spec protocols/smoke_suites/letters_multitemplate_v0.json --run-root "$NG_RUN_ROOT" \
  --output "$NG_REPORT_ROOT/generated/letters_multitemplate_v0_suite_summary.json"
uv run ng-smoke-suite-report-package --suite-summary "$NG_REPORT_ROOT/generated/letters_multitemplate_v0_suite_summary.json" \
  --output-dir /tmp/ng-smoke-suite-report-package
uv run ng-validate-smoke-suite-report-package --report-dir /tmp/ng-smoke-suite-report-package
```

The command writes a local run directory under:

```text
$NG_RUN_ROOT/{run_id}/
  distance_summary.json
  hidden_state_summary.json
  manifest.json
  structure_recovery_report.json
$NG_REPORT_ROOT/generated/
  letters_multitemplate_v0_suite_summary.json
```

The first smoke command persists summary statistics, derived pairwise distance reports, and manifests only. It does not persist raw activations or prompt text.

The initial prompt-set fixture is:

```text
protocols/prompt_sets/weekdays_v0.json
protocols/prompt_sets/months_v0.json
protocols/prompt_sets/letters_v0.json
protocols/prompt_sets/letters_multitemplate_v0.json
```

Validate prompt-set fixtures when editing prompt metadata. The validator checks schema, evidence class, final-token position, unique prompt IDs, structure-index coverage, grouped aggregation metadata, and absence of embedded activation or model-output payload fields without running model inference.

The generated manifest records `prompt_set_id`, `prompt_set_sha256`, `prompt_ids`, `concept_family`, `ground_truth_topology`, and checksums for both `hidden_state_summary.json` and `distance_summary.json`. It does not copy prompt text into the generated run artifacts.

`distance_summary.json` records cosine/euclidean pairwise distances between final non-padding token hidden states for selected layers. For grouped multi-template prompt sets, prompt-level states are averaged by declared structure label before distance matrices and structure scoring are computed. For `weekdays_v0`, it also records the cyclic-neighbor adjacency model implied by the prompt-set order. This is a smoke diagnostic only, not topology validation.

`structure_recovery_report.json` records a Spearman correlation between pairwise hidden-state distances and the known shortest-path distances in the prompt-set metadata, then compares that score against a structure-index permutation null. The exploratory gate is intentionally weak: at least one selected layer/metric must have positive Spearman correlation at or above the 95th percentile of the permutation null. This is still a smoke gate, not H1/H2 evidence.

`letters_multitemplate_v0_suite_summary.json` machine-checks the expected positive/control split for the latest grouped multi-template letter runs. It records the best layer/metric summary for each positive and shuffled-control report, verifies both reports in a pair use the same model revision, and passes only when each positive report passes while its shuffled control fails. It reads existing reports only and does not recompute activations.

The smoke suite report-package command renders the precomputed suite summary into paired `report.json` and `report.md` files. The validator checks claim class, required Markdown sections, pair-table presence, same-model pairing, positive/control gate behavior, and absence of persisted prompt text. It is still exploratory smoke packaging only, not benchmark evidence.

The versioned suite spec is:

```text
protocols/smoke_suites/letters_multitemplate_v0.json
```

The spec declares model/prompt-set pair identities. The CLI discovers the latest matching local reports under `$NG_RUN_ROOT`, so the validation command does not need hard-coded run IDs.

Validate the spec before summary generation when editing suite membership. The spec validator does not read run artifacts; it checks schema, required pair fields, unique pair IDs, distinct positive/control prompt sets, and absence of embedded prompt text or activation payloads.

The shuffled-label control fixture is:

```text
protocols/prompt_sets/weekdays_shuffled_labels_v0.json
protocols/prompt_sets/months_shuffled_labels_v0.json
protocols/prompt_sets/letters_shuffled_labels_v0.json
protocols/prompt_sets/letters_multitemplate_shuffled_labels_v0.json
```

These controls use matching public prompt families with intentionally wrong structure-index assignments. The expected behavior for the smoke gate is that a positive fixture can pass while its shuffled-label control does not pass.

Confirmed smoke runs on 2026-05-15:

| Model key | Prompt set | Run ID | Exploratory gate |
| --- | --- | --- | --- |
| `gpt2` | `weekdays_v0` | `smoke_gpt2_e7cc999e466d6a16` | pass |
| `gpt2` | `weekdays_shuffled_labels_v0` | `smoke_gpt2_c4cdb2fb2462e4a0` | fail |
| `distilgpt2` | `weekdays_v0` | `smoke_gpt2_8978c61f75d7067c` | pass |
| `distilgpt2` | `weekdays_shuffled_labels_v0` | `smoke_gpt2_4d92698be475140e` | fail |
| `gpt2` | `months_v0` | `smoke_gpt2_5db0320caff8f2a4` | pass |
| `gpt2` | `months_shuffled_labels_v0` | `smoke_gpt2_01dfc1fd6b1dfe96` | fail |
| `distilgpt2` | `months_v0` | `smoke_gpt2_f2a1387eb0173205` | pass |
| `distilgpt2` | `months_shuffled_labels_v0` | `smoke_gpt2_d7d479d65e82226c` | fail |
| `gpt2` | `letters_v0` | `smoke_gpt2_caf62d22047ea180` | pass |
| `gpt2` | `letters_shuffled_labels_v0` | `smoke_gpt2_848573619301419b` | fail |
| `distilgpt2` | `letters_v0` | `smoke_gpt2_39f15f119b8e569c` | fail |
| `distilgpt2` | `letters_shuffled_labels_v0` | `smoke_gpt2_5ce01e7cea3ea10c` | fail |
| `gpt2` | `letters_multitemplate_v0` | `smoke_gpt2_388781873cebb93a` | pass |
| `gpt2` | `letters_multitemplate_shuffled_labels_v0` | `smoke_gpt2_573b3eb7dad1991f` | fail |
| `distilgpt2` | `letters_multitemplate_v0` | `smoke_gpt2_73ca7e6384a88a44` | pass |
| `distilgpt2` | `letters_multitemplate_shuffled_labels_v0` | `smoke_gpt2_567d4290397e3974` | fail |

The single-template letter interval fixture is a useful boundary case: GPT-2 passes weakly, while DistilGPT-2 does not pass the exploratory gate. The grouped multi-template variant passes for both small models while its shuffled controls fail, which strengthens the smoke-test pipeline but remains exploratory. It is not robust topology evidence or an SNO metric claim.

## First Pythia 410M cyclic payload run

Before running the first benchmark payload extraction, source the lab environment and keep W&B offline unless intentionally syncing reviewed scalar telemetry:

```sh
source scripts/env-neural-geometry.sh
export WANDB_MODE=offline
hf auth whoami
```

The pinned Pythia 410M snapshot must already exist under:

```text
$HF_HUB_CACHE/models--EleutherAI--pythia-410m-deduped/snapshots/c4fc8d586d62df497f1f9b69d66d3ca419992d3e
```

The payload runner is intentionally local-files-only. It writes raw activation, behavior, metric-bundle, and summary payloads outside Git, records sha256 checksums, and logs only scalar/count/checksum-presence telemetry to W&B. It does not log prompt text, raw activations, logits, tensors, or model outputs to W&B.

Recommended command:

```sh
uv run ng-run-cyclic-benchmark \
  --run-manifest protocols/benchmark_contracts/cyclic_weekday_month_run_manifest_v0.json \
  --split-manifest protocols/benchmark_contracts/cyclic_weekday_month_split_manifest_v0.json \
  --gate-report protocols/benchmark_contracts/cyclic_weekday_month_gate_report_v0.json \
  --report-package protocols/benchmark_contracts/cyclic_weekday_month_benchmark_report_package_v0.json \
  --output-dir /tmp/ng-cyclic-benchmark-payload \
  --hf-hub-cache "$HF_HUB_CACHE" \
  --device auto
```

Expected outside-Git outputs:

```text
/tmp/ng-cyclic-benchmark-payload/
  cyclic_benchmark_execution_plan.json
  payload_run_summary.json
  activations/final_token_layers_12_24.safetensors
  behavior/final_token_layers_12_24.jsonl
  metrics/metric_bundle.json
```

`payload_run_summary.json` records the run ID, timestamp, model snapshot path, Hugging Face cache root, requested/resolved device, W&B telemetry mode/project/entity, artifact paths, artifact checksums, and no-prompt/no-raw-logit/no-raw-activation telemetry flags. Treat this as a payload run until emitted manifests and the benchmark report package validate; failed gates remain scientific outcomes and must be preserved as claim-blocking evidence.

For diagnostic follow-up on an existing metric bundle, write the family observer report outside Git:

```sh
uv run ng-diagnose-cyclic-families \
  --execution-plan /tmp/ng-cyclic-benchmark-payload/cyclic_benchmark_execution_plan.json \
  --metric-bundle /tmp/ng-cyclic-benchmark-payload/metrics/metric_bundle.json \
  --output /tmp/ng-cyclic-family-diagnostics/cyclic_family_diagnostics.json
```

This report is diagnostic only. It explains per-family G3/G4/G5 behavior, surface flags, declared-edge recall/rank summaries, adjacency AUC, nearest false-positive structural-distance profiles, positive/control pair deltas, and G5 decomposition fields for edge-rank recovery, thresholded adjacency recovery, cycle/line shape consistency, and exact graph-signature identity. It does not alter claim-blocking gates or embed prompt text, activations, logits, tensors, model outputs, or distance matrices.

For diagnostic follow-up on behavior top-token payloads, write the successor/operation-result behavior observer report outside Git:

```sh
uv run ng-diagnose-cyclic-behavior \
  --execution-plan /tmp/ng-cyclic-benchmark-payload/cyclic_benchmark_execution_plan.json \
  --behavior /tmp/ng-cyclic-benchmark-payload/behavior/final_token_layers_12_24.jsonl \
  --output /tmp/ng-cyclic-behavior-diagnostics/cyclic_behavior_diagnostics.json
```

This report is diagnostic only. It reports exact normalized successor-label, modular-addition result, or cyclic-offset result hit rates at top-1/top-3/top-5 from persisted top-token rows without embedding prompt text, logits, activations, hidden states, or raw model-output payloads. Operation-result labels are read from public prompt-set metadata and do not establish arithmetic-mechanism, behavior-alignment, topology recovery, SNO, H1/H2, or steering claims.

For targeted compass/chromatic prompt-surface ablations, do not change the default benchmark surface. Build a separate execution plan with explicit prompt-set selection and paired controls before running payload extraction:

```sh
uv run ng-plan-cyclic-benchmark \
  --run-manifest protocols/benchmark_contracts/cyclic_weekday_month_run_manifest_v0.json \
  --split-manifest protocols/benchmark_contracts/cyclic_weekday_month_split_manifest_v0.json \
  --gate-report protocols/benchmark_contracts/cyclic_weekday_month_gate_report_v0.json \
  --report-package protocols/benchmark_contracts/cyclic_weekday_month_benchmark_report_package_v0.json \
  --output-dir /tmp/ng-cyclic-ablation-plan \
  --prompt-set weekdays_v0 \
  --prompt-set months_v0 \
  --prompt-set compass_octants_v0 \
  --prompt-set compass_octants_fullword_v0 \
  --prompt-set chromatic_notes_v0 \
  --prompt-set chromatic_notes_symbolic_v0 \
  --prompt-set diatonic_notes_v0 \
  --prompt-set weekdays_shuffled_labels_v0 \
  --prompt-set months_shuffled_labels_v0 \
  --prompt-set compass_octants_shuffled_labels_v0 \
  --prompt-set compass_octants_fullword_shuffled_labels_v0 \
  --prompt-set chromatic_notes_shuffled_labels_v0 \
  --prompt-set chromatic_notes_symbolic_shuffled_labels_v0 \
  --prompt-set diatonic_notes_shuffled_labels_v0 \
  --prompt-set letters_multitemplate_v0 \
  --prompt-set letters_multitemplate_shuffled_labels_v0
```

When the plan validates, run the payload extractor with the same explicit prompt-set surface and a separate outside-Git output directory:

```sh
uv run ng-run-cyclic-benchmark \
  --run-manifest protocols/benchmark_contracts/cyclic_weekday_month_run_manifest_v0.json \
  --split-manifest protocols/benchmark_contracts/cyclic_weekday_month_split_manifest_v0.json \
  --gate-report protocols/benchmark_contracts/cyclic_weekday_month_gate_report_v0.json \
  --report-package protocols/benchmark_contracts/cyclic_weekday_month_benchmark_report_package_v0.json \
  --output-dir /tmp/ng-cyclic-ablation-payload \
  --hf-hub-cache "$HF_HUB_CACHE" \
  --device auto \
  --prompt-set weekdays_v0 \
  --prompt-set months_v0 \
  --prompt-set compass_octants_v0 \
  --prompt-set compass_octants_fullword_v0 \
  --prompt-set chromatic_notes_v0 \
  --prompt-set chromatic_notes_symbolic_v0 \
  --prompt-set diatonic_notes_v0 \
  --prompt-set weekdays_shuffled_labels_v0 \
  --prompt-set months_shuffled_labels_v0 \
  --prompt-set compass_octants_shuffled_labels_v0 \
  --prompt-set compass_octants_fullword_shuffled_labels_v0 \
  --prompt-set chromatic_notes_shuffled_labels_v0 \
  --prompt-set chromatic_notes_symbolic_shuffled_labels_v0 \
  --prompt-set diatonic_notes_shuffled_labels_v0 \
  --prompt-set letters_multitemplate_v0 \
  --prompt-set letters_multitemplate_shuffled_labels_v0
```

These ablations test prompt-surface confounds only: compass abbreviation versus full-word labels, chromatic word-sharp versus symbolic-sharp surfaces, and a natural-note-only diatonic subset. They are not replacement benchmark families and do not support claims without paired control and gate evaluation.

## Evidence class

This runbook is an implementation plan and local operations record. A successful download only verifies model cache availability. It does not validate SNO metrics, model behavior, hidden-state semantics, or steering claims.

## Validation path

- `source scripts/env-neural-geometry.sh`
- `hf auth whoami`
- `hf download openai-community/gpt2`
- `hf download distilbert/distilgpt2`
- confirm the downloaded snapshots are under `$HF_HUB_CACHE`, not under the Git repository.
- `uv run ng-validate-cluster-manifest tests/fixtures/cluster_manifests/valid_weekday_cluster_v0.json`

## Risks and rollback

- Risk: generated caches are accidentally placed inside the repo. Control: source the environment script before downloads and keep cache paths ignored.
- Risk: credential files enter Git. Control: never write tokens to repo files; rely on Hugging Face CLI auth storage outside Git.
- Rollback: remove local cache directories under `$NG_LAB_ROOT/cache` and re-download. Do not rewrite Git history unless a private artifact or credential was committed.
