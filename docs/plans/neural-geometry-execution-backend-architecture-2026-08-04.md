# Neural Geometry Execution-Backend Architecture

## Goal

Restore the original OpenChamber dual-Mac architecture as an explicit,
governed execution topology without conflating orchestration, independent
workers, RPC layer offload, or shared memory.

## Boundary

This slice adds a payload-free contract and static validator. It reads only
repository contracts and executable-surface governance. It does not inspect a
model cache, probe either Mac, contact OpenChamber, open a listener, build
llama.cpp, convert a model, load weights, run inference, or read experimental
payloads.

## Non-goals

- Do not authorize another capacity-jump or scientific one-shot.
- Do not promote the root RPC scripts beyond `reference_only`.
- Do not claim that Thunderbolt combines macOS unified-memory pools.
- Do not treat independent OpenChamber workers as tensor or layer sharding.
- Do not treat GGUF/RPC inference as compatible with the current hidden-state
  tomography artifacts before a validated adapter exists.

## Architecture

The contract separates three backends:

1. `single_host_pytorch_mps`: one model on one Apple Silicon host with native
   Hugging Face hidden-state extraction.
2. `openchamber_independent_workers`: OpenChamber assigns independent jobs to
   the M5 Max and M5 Pro, with Thunderbolt-bound SSH and artifact handoff.
3. `llama_cpp_rpc_layer_offload`: an M5 Max llama.cpp client distributes RPC
   buffers to an M5 Pro worker for a pinned GGUF model.

All three report `memory_pooling: false`. Resource accounting stays per host.
RPC adds link telemetry; it does not turn two Macs into one macOS memory domain.

## Evidence class

`PAYLOAD_FREE_EXECUTION_ARCHITECTURE_CONTRACT`. This is software architecture
and validation evidence only. It is not model feasibility, inference,
activation, topology, pocket, mechanistic, causal, or scientific evidence.

## Validation path

```sh
uv run pytest tests/test_execution_backend_architecture.py tests/test_project_governance.py -q
uv run ng-validate-execution-backend-architecture --repo-root .
```

The validator fails closed if the backends are conflated, any backend claims
pooled memory, RPC is promoted or authorized, a referenced surface is missing,
or the RPC hidden-state adapter block is removed.

## Risks and rollback

The main risk is treating this contract as execution readiness. Its next
eligible artifact is a separate payload-free llama.cpp RPC readiness contract
that pins the build, GGUF, bridge binding, split policy, telemetry, adapter, and
single-host equivalence design. Rollback is removal of this isolated contract,
module, test, CLI entry, documentation section, and maturity-ledger entry.
