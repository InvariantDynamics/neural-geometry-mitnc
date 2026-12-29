# llama.cpp tomography adapter runner v1

## Goal

Implement the smallest auditable bridge between the frozen tomography-adapter
contract and a future llama.cpp equivalence run. The bridge consists of a
pinned C++ capture source that observes GPT-NeoX residual-stream tensors through
the public llama.cpp evaluation callback, plus a Python finalizer and evaluator
that enforce exact token identity and the preregistered vector and geometry
gates.

## Boundary

This slice now includes repository-local software implementation, synthetic
conformance, and compile-only validation. The C++ target was configured,
compiled, and linked against a clean detached depth-one checkout of the exact
pinned llama.cpp revision. The resulting binary was exercised only through its
unauthorized fail-before-parse guard; it has not loaded a model, parsed RPC
arguments, captured a tensor, or performed equivalence evaluation.

The implementation binds llama.cpp commit
`6ea215d171fd31df943bf1ac8227129f2b963160`. At that revision, the public
`llama_context_params.cb_eval` scheduler callback can select the GPT-NeoX graph
nodes named `embd`, `l_out-(i-1)`, and `result_norm`; tensor bytes are copied
through `ggml_backend_tensor_get`. Hidden-state index 0 maps to `embd`, an
intermediate hidden-state index `i` maps to the output of block `i-1`, and final
hidden-state index `n_layer` maps to `result_norm`.

## Non-goals

- Download or convert any model or tokenizer.
- Start an RPC listener, invoke a remote command, or alter a firewall.
- Read the model cache, historical 12B results, Stage 2G payloads, or scientific
  prompt fixtures.
- Produce a real adapter capture or equivalence result.
- Authorize a Pythia-12B load, a scientific one-shot, or any pooled-memory
  claim.

## Assumptions

- Any future rebuild or capture uses the exact pinned llama.cpp revision and
  public headers.
- GPT-NeoX residual-stream graph nodes remain float32 at the capture boundary;
  the native adapter fails closed on any other dtype or unexpected shape.
- A future capture uses one unpadded public sentinel per decode, with no BOS,
  parsing of special tokens, sampling, or generated text.
- Capture packages and equivalence reports remain outside Git.

## Evidence class

`PINNED_NATIVE_COMPILE_ONLY_VALIDATION` plus synthetic adapter-runner
conformance. A passing result supports source compatibility with the pinned
public API, linkage, guard order, metric calculations, package integrity checks,
and corruption-control sensitivity. It is not model, RPC-runtime, capture,
equivalence, neural-geometry, pocket, scaling, mechanism, or scientific
evidence.

## Validation

```sh
uv run pytest \
  tests/test_llama_cpp_tomography_adapter_runner.py \
  tests/test_llama_cpp_tomography_adapter_contract.py \
  tests/test_project_governance.py \
  tests/test_validate_stage.py \
  -q
uv run ng-validate-llama-cpp-tomography-adapter-runner --repo-root .
uv run python scripts/validate_stage.py llama-cpp-tomography-adapter-runner
```

The preflight performs no native build, model access, network access, capture,
or equivalence execution during routine validation. It freezes native source
and compile-receipt hashes and runs an in-memory synthetic suite with two
positive controls, four required corruptions, and both threshold stages.

## Compile-only validation

On 2026-08-06, an isolated CMake 4.4.2 runtime configured a Release/static arm64
build with Apple Clang 21.0.0. Metal and RPC libraries were compiled, while
RDMA, tests, examples, tools, server, app, UI, downloads, and shared libraries
were disabled. The first link identified the obsolete target name `common`;
changing it to the pinned target `llama-common` resolved the defect. The final
target built successfully.

The outside-project binary is 10,158,952 bytes with SHA-256
`25329e4fee4a98fcc869ece77f8c0b872c835b6764abb0e27baaa42913b7849f`.
An unauthorized invocation supplied inert nonexistent model, fixture, output,
and loopback RPC arguments. It exited with status 1 at
`--authorize-adapter-capture` before common argument parsing, model-path reads,
or RPC registration. The machine-readable receipt is
`protocols/measurement_contracts/neural_geometry_llama_cpp_tomography_adapter_build_validation_v1.json`.

## Risks and rollback

- Compilation confirms API and linkage compatibility only. Callback tensor
  dtype, shape, and semantic behavior remain untested until a separately
  authorized public conformance capture.
- The native adapter currently accepts only float32 observer tensors. If the
  pinned graph exposes another dtype, stop and version the contract rather than
  silently converting an unreviewed representation.
- The native writer intentionally produces an unfinalized outside-Git package;
  the guarded Python finalizer adds file hashes before evaluation.
- Rollback is removal of the runner contract, native source directory, Python
  module, entry points, validation stage, tests, and this plan. No external
  runtime or model state was changed by this implementation slice.

## Promotion gate

The next eligible action is a read-only inventory for the exact public
Pythia-70M source snapshot and any already-present F16 GGUF asset, followed by a
separate decision on asset download or conversion. Compile-only validation does
not authorize model access, conversion, capture, RPC execution, equivalence,
Pythia-12B loading, or scientific execution.
