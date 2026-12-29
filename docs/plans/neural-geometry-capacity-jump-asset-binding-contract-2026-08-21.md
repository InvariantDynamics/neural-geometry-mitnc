# Neural Geometry Capacity-Jump Asset-Binding Contract

Date: 2026-08-21  
Status: payload-free contract and synthetic conformance only  
Authority: false

## Goal

Freeze the exact model identities, revisions, selected runtime-asset roles, byte-attestation schema, filesystem-containment checks, and outside-Git package manifest required before any capacity-jump model snapshot can later be attested under separate authority.

## Boundary

This slice binds the frozen capacity-jump preregistration, analysis-runner contract, resource-readiness amendment, and cell-universe amendment by canonical digest. It defines exact selected runtime-asset rosters for Pythia 410M and Pythia 12B and implements conformance against synthetic fake snapshots only.

The synthetic path requires a dedicated fixture marker, contained Hugging Face-style cache symlinks, streaming SHA-256, conditional LFS content-address matches, and stable file and symlink identity before and after hashing. Non-LFS Git-object blob IDs are classified but are not treated as content hashes. Its two-file package must be outside Git, contain no symlinks, and use a manifest written last to bind the attestation bytes and size.

The marker establishes caller-declared synthetic provenance only; it cannot cryptographically prove that a matching directory is unrelated to a real cache. Synthetic receipts therefore do not claim that real-cache exclusion was verified.

## Non-goals

- Reading or attesting a real model cache.
- Committing real, guessed, null, or placeholder model-asset hashes.
- Loading a model, deserializing weights, instantiating a tokenizer, or running inference.
- Generating prompts, activations, logits, metrics, pockets, or capacity-jump results.
- Authorizing the capacity one-shot or reopening any Stage 2G role.

## Assumptions

- The selected 410M safetensors file and selected 12B indexed PyTorch shards remain those frozen by the resource-readiness amendment.
- `config.json` and the three frozen tokenizer assets are runtime dependencies for both models; the 12B index is also an exact selected runtime dependency.
- Non-roster repository files are outside this selected-runtime-asset binding and must not be read by the future attestor.
- A real-cache attestation requires a new artifact that explicitly grants that authority and supplies an operational path without changing this contract after observing bytes.

## Evidence class

`PAYLOAD_FREE_PREEXECUTION_MODEL_ASSET_BINDING_CONTRACT`

Synthetic package output is only `SYNTHETIC_FAKE_SNAPSHOT_ASSET_ATTESTATION_CONFORMANCE`. It is not evidence about real model bytes, model behavior, loadability, scientific reproducibility, geometric pockets, or a capacity-conditioned transition.

## Validation path

Focused conformance:

```bash
uv run pytest tests/test_capacity_jump_asset_binding.py -q
```

The tests rebuild the committed contract from its four upstream bindings, reject digest/roster/authority mutation, create two tiny fake Hugging Face-style snapshots outside Git, exercise both Git-object and LFS-style blob IDs, stream-hash their synthetic blobs, reject link escape, link-swap races, unstable file identity, empty packages, and malformed JSON-object shapes, validate exact package membership and manifest binding, and confirm that the payload-free contract CLI reports no cache read or execution authority.

## Risks and rollback

- The selected runtime roster may omit an asset later proven necessary by an authorized loader trace. Resolve that with a new pre-access amendment; do not silently broaden this frozen roster.
- Filesystem identity fields and symlink behavior are platform-sensitive. Synthetic conformance validates the implementation contract on the current host but does not establish future production readiness or prove fixture provenance.
- A time-of-check/time-of-use race can never be eliminated by a receipt alone. Stable pre/post identity and content-address matching make it fail closed; a future real-cache implementation should preserve the same rule.
- Rollback requires removing the four contract files together with their runner, load-calibrator, CLI, validation, documentation, and governance bindings. Partial deletion intentionally leaves the authority-bearing surfaces fail-closed. No cache, model, external package, or external state was changed by this slice.
