# Neural Geometry llama.cpp RPC Readiness Contract

## Goal

Define the evidence required to promote the dual-Mac llama.cpp RPC backend from
an experimental reference to operational-preflight readiness while preserving
the current neural-tomography artifact and scientific-authority boundaries.

## Boundary

This slice is payload-free and repository-local. It binds the existing backend
architecture, hashes the three reference scripts, records their blockers, and
freezes seven readiness axes plus the future outside-Git manifest contract. It
does not inspect either Mac, model storage, OpenChamber, network interfaces,
routes, listeners, processes, or experimental payloads.

## Non-goals

- Do not install or build llama.cpp.
- Do not download, convert, inspect, or load a model.
- Do not start `rpc-server`, `llama-server`, or any network listener.
- Do not run SSH, probe a host, benchmark a link, or change a firewall.
- Do not promote the root setup, client, or server scripts beyond
  `reference_only`.
- Do not claim that RPC pools macOS unified memory.
- Do not authorize an RPC smoke test or capacity-jump scientific one-shot.

## Assumptions

- `<worker-ssh-alias>` remains the intended private bridge alias, but its current route
  and link type must be directly reverified before they can satisfy readiness.
- The current PyTorch/MPS tomography artifacts require hidden-state-like layer
  observations; an HTTP generation endpoint alone is not equivalent.
- GGUF conversion and quantization change the execution representation and must
  have explicit provenance and a predeclared equivalence gate.
- Resource accounting remains per host plus link telemetry, never the sum of
  the two machines' physical or available memory.

## Reference-prototype findings

The exact current scripts are SHA-256 bound by the contract. Their behavior is
useful design evidence but not runtime authority:

- `setup_dual_mac.sh` clones an unpinned llama.cpp default branch and performs
  mutating package/build work.
- `rpc_server_m5pro.sh` can build at launch and defaults its listener to
  `0.0.0.0`.
- `rpc_client_m5max.sh` contains illustrative worker/model defaults, starts an
  HTTP server, and describes an approximate 40-percent offload without an exact
  distribution configuration or observed residency receipt.

Any script change invalidates the static binding and requires contract review.

## Readiness axes

1. Exact llama.cpp source, build environment, command, and binary provenance on
   both hosts.
2. Exact source-model, tokenizer, conversion, quantization, GGUF, and rights
   provenance.
3. Private bridge routing, peer identity, specific-address listener binding,
   firewall, latency, and throughput evidence.
4. Deterministic RPC endpoint, placement, context, batch, parallelism, seed,
   and observed-residency policy.
5. Per-host memory, RSS, swap, pressure, thermal, lifecycle, and link telemetry.
6. A validated tomography layer-output adapter with synthetic conformance and
   tamper rejection.
7. A preregistered single-host-versus-RPC equivalence test using non-scientific
   sentinel prompts and thresholds frozen before results are observed.

Every axis is blocked. The future readiness manifest may report operational
preflight evidence, but it cannot authorize RPC execution or scientific use.

## Evidence class

`PAYLOAD_FREE_RPC_READINESS_CONTRACT`. This is a static software/governance
artifact. It is not proof of a working Thunderbolt lane, compatible binaries,
model feasibility, RPC residency, tomography equivalence, a neural pocket, or
any scientific claim.

## Validation path

```sh
uv run pytest \
  tests/test_llama_cpp_rpc_readiness.py \
  tests/test_execution_backend_architecture.py \
  tests/test_project_governance.py \
  -q
uv run ng-validate-llama-cpp-rpc-readiness --repo-root .
```

The validator reads only committed-style repository artifacts. It fails closed
on contract drift, reference-script drift, architecture drift, RPC governance
promotion, missing axes, any readiness-axis promotion, or any authority flag.

## Risks and rollback

The primary risk is treating a complete checklist as evidence that the backend
already works. The next eligible artifact is a separately authorized,
outside-Git readiness manifest populated from exact host, build, model, route,
adapter, and equivalence evidence. Rollback is removal of this isolated
contract, module, test, CLI entry, documentation, and governance entry.
