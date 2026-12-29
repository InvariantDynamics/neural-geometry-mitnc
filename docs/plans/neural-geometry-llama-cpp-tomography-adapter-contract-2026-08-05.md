# llama.cpp tomography-adapter and equivalence contract

Date: 2026-08-05  
Status: implemented and validated as a payload-free preregistration; adapter implementation and execution blocked

## Goal

Define the exact observer interface and numerical decision rule required before
llama.cpp RPC outputs can enter the Neural Geometry/Tomography measurement path.
The conformance question is deliberately narrow:

> Given identical Pythia weights, token IDs, prompts, observer layers, and final
> token positions, does the candidate backend reproduce both the reference
> residual vectors and their prompt-by-prompt cosine-distance geometry?

Passing this contract would establish only backend observer conformance. It
would not establish pooled memory, Pythia-12B load readiness, model capacity,
pocket existence, topology, mechanism, scaling, or scientific validity.

## Boundary and non-goals

This slice creates a frozen contract, validator, tests, documentation, CLI, and
governance entry. It does not implement or build the C++ adapter, clone or build
llama.cpp, download or convert a model, change firewall state, start a listener,
run a remote command, access model caches, load a model, read historical 12B
outputs, inspect scientific prompt fixtures, or execute equivalence.

All future capture and equivalence packages must remain outside Git. Public
sentinel strings are committed because they are the immutable non-scientific
input contract, not an experimental or held-out payload.

## Frozen lineage

- RPC remediation plan SHA-256:
  `13bdfbc5cf7d1a63ba5fcd6c460359b295f2e4c525c07a27ea19624692a959f1`
- Capacity-jump analysis contract SHA-256:
  `cc2778a61d88bd582c44501d23c45c32d49a347f4ca8cf5913f5e4f531d12d28`
- Model registry SHA-256:
  `d9bd80ebc2b38b23bdcab6f6e69eeb4b1f9b58a9ecfd7094b37729cb12d00595`
- llama.cpp commit:
  `6ea215d171fd31df943bf1ac8227129f2b963160`
- Conformance model: `EleutherAI/pythia-70m-deduped` at
  `e93a9faa9c77e5d09219f6c868bfc7a1bd65593c`
- Future target: `EleutherAI/pythia-12b-deduped` at
  `39c1bd94f9dbe4ebd1d191f364cb33a2e5c47707`

The exact model snapshots, source weights, tokenizer artifacts, F16 GGUF,
toolchains, adapter source, and binaries still require execution-time SHA-256
receipts. This static contract does not claim those artifacts exist.

## Observer contract

The measured object remains the final non-padding token residual-stream hidden
state. Selected tensors are copied to contiguous CPU float32 without
backend-specific normalization or alignment. Logits and generated text cannot
substitute for hidden states.

Pythia-70M conformance uses:

| Transformers index | Required llama.cpp semantic location |
|---:|---|
| 0 | token embedding output / input to block 0 |
| 3 | input to block 3 / output of block 2 |
| 6 | output-head input after final normalization |

The static Pythia-12B crosswalk remains:

| Transformers index | Required llama.cpp semantic location |
|---:|---|
| 18 | input to block 18 / output of block 17 |
| 36 | output-head input after final normalization |

The preferred future implementation is a separately built
`ng-llama-tomography-adapter` linked against the pinned public llama.cpp headers
and libraries. It uses `llama_context_params.cb_eval` for graph-node selection
and `ggml_backend_tensor_get` for capture. Selecting the internal context helper
would require a new contract version and design review; it is not an automatic
fallback.

## Tokenization and sentinel fixture

Eight fixed UTF-8 sentinel strings cover ordinary prose, letters, digits,
punctuation, a calendar sentence, a literal newline, a leading space, and tabs.
No Unicode or whitespace normalization is allowed. Both tokenizers run without
special tokens, BOS insertion, padding, truncation, or special-token parsing.
Every signed int32 token-ID sequence must match exactly.

The sentinel fixture cannot be used to fit thresholds. No capacity-jump,
Stage 2G, historical 12B, private, or held-out prompt enters this contract.

## Capture artifacts

Each producer writes a four-file, hash-complete outside-Git package:

- `adapter_capture_manifest.json`
- `token_ids.i32le`
- `hidden_states.f32le`
- `manifest.json`

The logical hidden-state shape is prompt × layer × hidden dimension, stored as
little-endian IEEE-754 float32. Prompt text is not copied into the package;
rows use sentinel IDs and the fixture digest. The manifest binds model, source,
GGUF, tokenizer, llama.cpp commit, adapter source/binary, host, toolchain,
device, command arguments, layer semantics, tensor metadata, timing, exit
status, and telemetry.

## Preregistered metrics and thresholds

Stage A requires exact token IDs for all eight sentinels.

Stage B compares Transformers/MPS float16 with single-host llama.cpp Metal F16.
Every prompt/layer vector must satisfy:

- cosine similarity ≥ `0.999`;
- normalized RMSE ≤ `0.03`;
- maximum absolute error ≤ `0.20 × max(1.0, reference max absolute value)`.

For every layer, each backend subtracts its sentinel-set mean vector, L2
normalizes every centered row, and forms the prompt-by-prompt cosine-distance
matrix. Zero or nonfinite centered norms fail closed. The matrices must satisfy
maximum element delta ≤ `0.01` and relative Frobenius error ≤ `0.02`.

Stage C compares single-host llama.cpp Metal F16 with RPC llama.cpp Metal F16.
Every prompt/layer vector must satisfy:

- cosine similarity ≥ `0.9999`;
- normalized RMSE ≤ `0.01`;
- maximum absolute error ≤ `0.05 × max(1.0, reference max absolute value)`.

For every layer, the same centered cosine-distance matrix must satisfy maximum
element delta ≤ `0.0025` and relative Frobenius error ≤ `0.005`.

These are pre-output engineering conformance thresholds, not statistically
calibrated scientific thresholds. They intentionally combine directional,
scale-sensitive, and relational checks. No mean or median can hide a failing
prompt/layer row, nonfinite tolerance is zero, and Procrustes rotation, scale
fitting, or other alignment is forbidden. Relaxing a threshold after seeing a
result requires a new versioned contract and cannot overwrite the failure.

## Controls and decision rule

Self-identity and serialized round-trip captures must pass exactly. Four
negative controls must each be rejected by at least one required gate:

- map layer 0 to layer 3;
- cyclically permute prompt rows;
- capture token position minus one;
- multiply candidate vectors by 1.25.

Stages A, B, C, and every control disposition must pass. A failure is preserved
without automatic retry. A passing package makes a separately authorized
Pythia-12B F16 load-only calibration eligible for review; it does not authorize
that load and never authorizes a scientific one-shot.

## Validation

```sh
uv run pytest \
  tests/test_llama_cpp_tomography_adapter_contract.py \
  tests/test_llama_cpp_rpc_remediation_plan.py \
  tests/test_project_governance.py \
  -q
uv run ng-validate-llama-cpp-tomography-adapter-contract --repo-root .
```

## Risks and rollback

- The callback may not expose the required graph nodes with stable names. Stop
  and version the contract; do not silently use an internal API.
- Cross-backend FP16 differences may fail the preregistered thresholds. Preserve
  the failure and investigate layer, token, dtype, kernel, and serialization
  lineage before proposing a new contract.
- A geometry-only comparison could hide coordinate errors, so vector-level and
  geometry-level gates are both mandatory.
- Rollback is deletion of this additive contract surface before commit. It has
  no runtime, host, network, cache, or model side effects.
