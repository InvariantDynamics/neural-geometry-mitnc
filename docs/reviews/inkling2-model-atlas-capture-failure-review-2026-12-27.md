# Inkling-2-Mini full-model capture v1 one-shot failure review

Date: 2026-12-27
Disposition: `INKLING2_FULL_MODEL_CAPTURE_V1_ONE_SHOT_FAILED_DEGENERATE_DISTANCE_RANKS`
Retry disposition: `NO_RETRY_UNDER_V1`
Scientific falsifier: `false`

## Executive conclusion

The owner-authorized full-model capture one-shot
(`pythia410m-inkling2-mini-model-atlas-capture-20261227-v1`) ran once on the
M1 Max and **failed** after six of 26 prompt groups, before the first
aggregate-only capture package could be published. The authorization is
consumed. The failure is preserved in the attempt and failure receipts and in
the run log; no package was written.

The cause is a contract edge case, not a model falsifier: the capture computed
the formal-v1 vector for **visit 0**, where the captured state is the
normalized final-token input embedding. In the frozen G4 v0.4 roster every
structure unit of a group shares the same multiset of final-token templates, so
all unit states are identical at visit 0. For 12-unit groups this produced a
spurious degenerate vector from floating-point noise; for the 8-unit group
`compass_octants_shuffled_labels_v0` every pairwise cosine distance tied
exactly, and `formal_metrics._pearson_correlation` raised:

```text
ValueError: metric fidelity is undefined for constant distance ranks
```

Visit 0 is structurally unmeasurable under the formal-v1 Spearman term for
these prompt sets. A successor capture protocol must record an explicit
abstention for degenerate visit states instead of computing a vector or
aborting. The consumed v1 protocol may not be retried.

## Exact source binding

| Field | Frozen value |
| --- | --- |
| One-shot run ID | `pythia410m-inkling2-mini-model-atlas-capture-20261227-v1` |
| Protocol ID | `neural_geometry_inkling2_model_atlas_capture_protocol_v1` |
| Protocol canonical SHA-256 | `213afc5d8e5f536692371362aa88cfb1747c99e55b2e4602d796f4e36b21d1da` |
| Protocol file SHA-256 | `3d2a40423d37b8e78caafea3af2b71e9590cfc48b74c0cecac14643a3635e440` |
| Model | `Inkling-2-Mini-oQ4e-mtp`, 15 checkpoint files, `16,873,811,514` bytes |
| Host / runtime | local Apple M1 Max host, Apple M1 Max, 32 GiB, macOS 26.2; Python `3.11.18`, oMLX `0.8.9`, MLX `0.32.5` |
| Attempt started (`attempt-receipt.json`) | `2026-12-27T22:15:01.968999Z` |
| Failed at (`failure-receipt.json`) | `2026-12-27T22:16:20.307257Z` |
| Exit status | `1` |
| Attempt receipt SHA-256 | `bc0daf34779d9c621ee07f95c36769db30728f61961560695dd1abf0a104e44e` |
| Failure receipt SHA-256 | `4793ce5f45a2363bda90a21953dc90ec03ecc9473ad28c5321a9465d04e4b14b` |
| Run log SHA-256 | `900ca08de6190984ec0b39798b2b313e9cef6c651e609e5bfaac566774568b91` |

Exact command run on the M1 Max:

```sh
cd ~/neural-geometry-lab/code/neural-geometry
env -u HF_HUB_OFFLINE -u TRANSFORMERS_OFFLINE PYTHONPATH=src \
  /opt/homebrew/Cellar/omlx/0.8.9/libexec/bin/python3.11 \
  -m neural_geometry.inkling2_model_atlas_capture \
  --repo-root . \
  --protocol protocols/measurement_contracts/neural_geometry_inkling2_model_atlas_capture_protocol_v1.json \
  --model-dir ~/.omlx/models/Inkling-2-Mini-oQ4e-mtp \
  --output-dir ~/neural-geometry-lab/runs/2026-12-27-inkling2-model-atlas-capture/package \
  --attempt-receipt ~/neural-geometry-lab/runs/2026-12-27-inkling2-model-atlas-capture/attempt-receipt.json \
  --failure-receipt ~/neural-geometry-lab/runs/2026-12-27-inkling2-model-atlas-capture/failure-receipt.json \
  --authorize-inkling2-model-atlas-capture-one-shot
```

Preserved copies:

- M1 Max: `~/neural-geometry-lab/runs/2026-12-27-inkling2-model-atlas-capture/`
  (`attempt-receipt.json`, `failure-receipt.json`, `run.log`; no `package`
  directory exists)
- M5 Max: `$NG_LAB_ROOT/reports/2026-12-27-inkling2-model-atlas-capture/`

## Preserved failure receipt

```json
{
  "atomic_package_published": false,
  "authorization_consumed": true,
  "error_message": "metric fidelity is undefined for constant distance ranks",
  "error_type": "ValueError",
  "failed_at": "2026-12-27T22:16:20.307257Z",
  "one_shot_run_id": "pythia410m-inkling2-mini-model-atlas-capture-20261227-v1",
  "protocol_canonical_sha256": "213afc5d8e5f536692371362aa88cfb1747c99e55b2e4602d796f4e36b21d1da",
  "replication_opened": false,
  "schema_version": "sno.inkling2_model_atlas_capture_failure.v1",
  "scientific_falsifier": false
}
```

## What ran

1. The running oMLX server model was unloaded to free unified memory
   (`/health` showed `loaded_count: 0`, `current_model_memory: 0`). The capture
   process then validated the protocol file, the model config, the 15-file
   checkpoint digest roster, and the 26-group v2 roster.
2. An attempt receipt was written before model load. The model loaded, the
   49-visit repeated-forward determinism check on the first prompt passed, and
   six group progress records were printed (indices 1–6, `chromatic_notes_*`
   and `clock_hours_*`).
3. While processing group 7 (`g4_v04__compass_octants_shuffled_labels_v0`),
   `compute_full_model_visit_vectors` called
   `observer.formal_v1_vector_from_prompt_states` and raised
   `ValueError: metric fidelity is undefined for constant distance ranks`.
   The runner wrote the failure receipt, removed the staging directory, and
   exited `1`. No package directory exists.
4. The oMLX server model was reloaded afterwards; `/health` returned
   `loaded_count: 1`.

The six completed group progress records include the degenerate visit-0 vector
identical across all six groups:

```text
visit0_vector = [0.859061200236316, 0.0, 1.5882352941128823, 0.08333333333333333]
```

## Root cause (reproduced without model access)

The visit schedule maps visit `0` to the state entering layer `0`. In the oMLX
`Inkling2TextModel.__call__` this is `self.embed_norm(self.embed(inputs))`
evaluated at the final non-padding token, so the state depends only on the
final token ID.

For every one of the 26 opened G4 v0.4 groups, the final token of each prompt
comes from the same three templates within a structure unit (for the cycle
groups the token IDs are `153521`, `149884`, `152610`, the words "comes", "is",
and "gives"). `aggregate_unit_states` therefore produces identical unit states
at visit 0 for every structure unit.

- With 12 units (`chromatic_notes_*`, `clock_hours_*`), pairwise cosine
  distances were floating-point noise in two values (`-1.776e-15` and
  `2.220e-16`), so the clipped distances were `0.0` and `2.220e-16`. The ranks
  were not constant, so Spearman returned an arbitrary value and the logged
  `visit0_vector` was produced.
- With 8 units (`compass_octants_shuffled_labels_v0`), all 28 pairwise
  distances were the same tiny value (`2.220e-16`), so `_average_ranks` had
  zero variance and `_pearson_correlation` raised the preserved error.

Reproduction using the frozen tokenizer and a deterministic synthetic embedding
table (no model load, no weights read) reproduces the exact failure for
`compass_octants_shuffled_labels_v0` and the exact logged visit-0 vector
`[0.859061200236316, 0.0, 1.5882352941128823, 0.08333333333333333]` for the
12-unit groups. Visits 6/18/30 are not degenerate: the entering layer-6 state
is content-dependent across units.

## What this changes

- The capture protocol v1 authorization is consumed and the one-shot failed.
  It may not be retried, refit, or regenerated under the same protocol.
- No capture package exists, so the v2 Inkling Model Atlas surface
  (`sno.neural_atlas_inkling2_model_atlas.v2`) still cannot be built from a
  full-model capture; the v1 read model bound to the preserved 11-visit v2
  experiment package remains valid.
- No scientific claim changes. The failure receipt records
  `scientific_falsifier: false`; the preserved Inkling E2 result is unchanged,
  the four `letters` replication groups remain sealed, and no atlas admission
  is established.
- The successor must:
  1. detect identical unit states / constant (or non-positive) observed
     distances before calling the formal-v1 Spearman term and record an
     explicit per-group, per-visit `ABSTAIN_DEGENERATE_DISTANCE_RANKS` state
     with no vector instead of computing a spurious vector or aborting;
  2. use a new versioned capture protocol, fresh reserved run ID, and separate
     explicit one-shot authorization (the v1 one-shot is consumed);
  3. update the v2 Atlas read model/validator to accept explicit abstained visit
     states rather than assuming 49/49 numeric vectors; and
  4. keep every authorization flag false in the committed contract.

## Claim adjudication

Supported: the guarded capture path correctly validated the frozen protocol,
model digests, roster, and determinism check; it preserved an honest failure
with a failure receipt and no partial package; and it consumed the one-shot as
designed.

Not established: a 49-visit Inkling-2-Mini capture, visit-0 formal-v1 metric
vectors, loop dynamics from a live full-model capture, or any new scientific
claim.

## Validation boundary

Routine validation never loads the model. The failure diagnosis used only the
frozen tokenizer, the committed prompt-set fixtures, and synthetic embeddings.
The failed attempt is preserved outside Git; no live capture was repeated.
