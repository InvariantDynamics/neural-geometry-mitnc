# llama.cpp RPC remediation plan

Date: 2026-08-04  
Status: implemented and validated as a payload-free static plan; execution blocked

## Outcome

This plan converts the failed dual-Mac readiness inventory into an exact,
auditable implementation sequence for a Pythia-12B F16 llama.cpp RPC backend.
It does not clone or build llama.cpp, download or convert a model, change a
firewall, start a listener, issue a remote command, load a model, inspect an
experiment payload, or authorize a scientific run.

The backend remains distributed layer offload across two independent unified
memory systems. It is not fused or pooled memory. Readiness and telemetry are
evaluated independently for the M5 Max, M5 Pro, and `bridge0` link.

## Frozen inputs

- llama.cpp remote: `https://github.com/ggml-org/llama.cpp.git`
- llama.cpp commit: `6ea215d171fd31df943bf1ac8227129f2b963160`
- readiness contract canonical SHA-256:
  `f52cab1f6e0e51898b5dc533285c4568aa7bb6ee0b960eed4a69f7f5149674ac`
- read-only inventory raw SHA-256:
  `1e723645f21e44946060f465fd52f0f3cb44d42479c87a35cad09a9a854d2021`
- read-only inventory canonical SHA-256:
  `2b0fa96fc8caf6395937a9b754d683c802229bca2d4667456680b9fa9af9adb1`
- model registry canonical SHA-256:
  `d9bd80ebc2b38b23bdcab6f6e69eeb4b1f9b58a9ecfd7094b37729cb12d00595`
- Pythia-12B source: `EleutherAI/pythia-12b-deduped` at
  `39c1bd94f9dbe4ebd1d191f364cb33a2e5c47707`
- adapter baseline: `EleutherAI/pythia-70m-deduped` at
  `e93a9faa9c77e5d09219f6c868bfc7a1bd65593c`

The machine-readable contract additionally binds SHA-256 values for the
inspected upstream RPC, conversion, GPT-NeoX, argument, public callback, and
internal layer-input source files. Those bindings prove what was inspected;
they are not build or runtime evidence.

## Provisioning design

A separately authorized provisioning slice must create a clean detached
checkout at the exact commit outside Git and build Metal plus RPC support with
`GGML_NATIVE=OFF`. The exact CMake configure and target-build argument arrays
are frozen in the contract. Required targets are `ggml-rpc-server` and
`llama-cli`.

Each host must emit its own source, toolchain, CMake cache, binary path, SHA,
architecture, and code-signing receipts. Binary hash equality is not required
across the different macOS environments, but exact source/configuration lineage
and a protocol-compatibility receipt are required. The legacy root RPC scripts
remain reference-only and may not be promoted or invoked by this plan.

## Pythia F16 conversion design

The first primary artifact is
`pythia-12b-deduped-r39c1bd94-f16.gguf`. Conversion must consume a local exact
model snapshot, use the conversion program from the pinned llama.cpp checkout,
and run its dry-run mode first. Remote conversion mode is forbidden. Source
weights, tokenizer files, command arguments, logs, GGUF metadata, byte size,
and SHA-256 must form one lineage receipt.

No Q4 or Q8 artifact is authorized before the F16 equivalence ladder passes.
This avoids mixing adapter correctness, RPC distribution, and quantization
error in the first comparison.

## Transport and placement design

The only planned worker endpoint is `<worker-endpoint>` on `bridge0`; wildcard
binding and automatic Wi-Fi fallback are forbidden. The controller remains
`<controller-ip>`. Route, interface, peer identity, and firewall posture must be
revalidated before a listener is authorized. The observed disabled firewalls
remain a blocker; this plan does not authorize changing them.

The allocation policy is 60 percent M5 Max and 40 percent M5 Pro, with
`--gpu-layers all` and layer split mode. This policy is not yet a literal
`--tensor-split` vector. The adapter must first run RPC device discovery, record
the enumerated order, and only then derive and freeze the vector. Default
proportional placement and experimental tensor split mode are forbidden.

## Tomography adapter design

The preferred implementation uses the public context evaluation callback to
select the pinned GPT-NeoX graph tensors and copies them through the backend
tensor API into float32 host vectors. The pinned source also contains internal
layer-input capture helpers, but they are classified as an unstable fallback
requiring a separate design review.

The initial Pythia-12B crosswalk is:

| Transformers hidden state | llama.cpp semantic location |
|---:|---|
| 18 | input to GPT-NeoX block 18, equivalently output of block 17 |
| 36 | input to the output head after final normalization, derived from block 35 |

The observer is the final input-token vector. Token IDs and order must match;
the emitted value is one float32 hidden-size vector per observer layer. Logits,
generated text, or backend-specific normalization cannot substitute for hidden
states. The adapter must preserve the existing activation artifact schema and
lineage, and scientific prompts cannot be used to fit it.

## Equivalence and operational gates

The sequence is fail-closed:

1. Exact Transformers-versus-llama.cpp token-ID identity on Pythia-70M.
2. Single-host Transformers/MPS versus single-host llama.cpp F16 adapter output
   on Pythia-70M.
3. Single-host llama.cpp F16 versus RPC llama.cpp F16 on Pythia-70M.
4. Only after those pass, Pythia-12B F16 RPC load and adapter smoke without a
   scientific payload.

The comparison metrics are frozen, but numeric tolerances are intentionally not
invented in this plan. A separate payload-free preregistration must freeze
cosine-similarity, normalized-RMSE, maximum-absolute-error, finite-value, shape,
and token-identity gates before any equivalence execution. Threshold selection
after seeing a comparison result is forbidden.

Lifecycle telemetry covers baseline, worker ready, device discovery, pre-load,
loaded, adapter-forward, and release. It records memory, RSS, peak RSS, swap,
memory pressure, thermal pressure, process state, link counters, latency, and
measured throughput per host/link. Negotiated 80 Gb/s is not a throughput
measurement. Release requires no remaining model or RPC process.

## Authority sequence

- Phase A: static contract validation. Authorized by the current slice.
- Phase B: exact source/build provisioning. Requires separate authorization.
- Phase C: Pythia-70M adapter development and equivalence. Requires separate
  authorization and frozen numeric thresholds.
- Phase D: Pythia-12B F16 RPC load-only calibration. Requires separate
  authorization.
- Phase E: Pythia-12B scientific one-shot. Requires new explicit one-shot
  authority and cannot inherit Phase D authority.

The next eligible repository artifact is a payload-free tomography adapter and
equivalence contract. No execution authority is created by that eligibility.

## Validation

```sh
uv run pytest \
  tests/test_llama_cpp_rpc_remediation_plan.py \
  tests/test_llama_cpp_rpc_readiness.py \
  tests/test_project_governance.py \
  -q
uv run ng-validate-llama-cpp-rpc-remediation-plan --repo-root .
```
