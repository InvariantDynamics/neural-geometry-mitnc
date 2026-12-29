# Inkling-2-Mini module taps and the neuron-basis literature: what SNO can test

Date: 2026-12-27
Status: `RESEARCH_SYNTHESIS_AND_PROBE_DESIGN_NO_LIVE_CAPTURE_AUTHORIZED`
Module-tap contract: `docs/plans/inkling2-module-tap-contract-2026-12-27.md`
Capture protocol: `protocols/measurement_contracts/neural_geometry_inkling2_module_tap_capture_protocol_v1.json`

## 1. External anchor

Primary source: Nick Cammarata, Curt Tigges, Mathilde Papillon, Aidan Lim, Luna,
Tom McGrath, **"Neuron-Based Attention Might Just Work"**, Goodfire Research,
December 23, 2026, <https://www.goodfire.com/research/neuron-based-attention-might-just-work>.

**What they claim and demonstrate** (summarized from the article, not our
measurement):

- They introduce query and key neurons into all 24 layers of
  **Inkling-2-Mini**, which already has output/value neurons through its
  gated attention. Each of the 24 query heads (128-dimensional) and 8 key
  heads (shared by three query heads each) gets 256 ReLU neurons, with a 7%
  firing-rate cap and two-stage training while the rest of the model is
  frozen.
- Their modified model stays close to the original: average KL divergence
  about `0.05` nats per token at 32k context on ordinary text and `0.09` on
  held-out reasoning traces; it is within about 2 points on four of eight
  benchmarks (larger gaps on MMLU-Pro `-4.8` and GPQA Diamond `-8.6`).
- Sparsity of attention neurons: on average about `12` of a head's 256 query
  neurons and `15` of its 256 key neurons fire at a given word; `3-4%` of all
  query and key neurons account for `90%` of what is written, similar to the
  `3%` figure they report for MLP neurons. Without a sparsity penalty, `54%`
  of OV neurons are needed for the same threshold; keeping the largest half of
  OV activations barely changes next-word predictions (`KL 0.02`), while a
  quarter costs `0.10` and an eighth `0.33`.
- Weak activations matter less than their magnitude suggests: removing weak
  query/key activations did about half the damage of removing random
  activations of the same total magnitude (`0.16`/`0.15` KL vs random), and
  more than five times less for OV (`0.44`); the weakest MLP band showed a
  similar pattern (`2.0` vs `0.42` KL).
- They break an induction head into query-neuron clusters specializing in
  letters, word pieces, content words, small words, and punctuation.
- Their architecture notes for Inkling-2-Mini: Inkling does **not** use RoPE
  (it adds a relative-position bias), mixes each key with the three prior
  tokens, rescales both sides, and adds a position bias. They also note that
  `Qwen3.5-2B` uses linear attention (Gated DeltaNet) in many layers, while
  Inkling does not.
- Their stated limits: not all model information is stored in single neurons or
  simple assemblies; the QK-neuron model does not yet match the baseline on
  every benchmark; most of the model stayed frozen.
- Their released model is `Goodfire/Inkling-2-Mini-QK-Neurons` — a
  **different checkpoint** from our `Inkling-2-Mini-oQ4e-mtp`, produced by
  training new Q/K projections.

**Why this matters to us:** they modify and study the exact architecture we
observe. Our observer stack already binds Inkling's 24 layers, 48 layer visits
plus the visit-48 readout, its 128-expert top-8 MoE, and its hybrid
sliding-window/full attention. What we lack is visibility **inside** a layer
visit, between attention and MLP.

## 2. What our stack measures and what module taps add

The current frozen observer (`inkling2_observer.capture_visit_states`) captures
the partial block sum entering each layer visit and the final-norm readout, and
summarizes each prompt set with the formal-v1 vector
`[PSE_v1, Spearman_fidelity, LGD_v1, neighbor_edge_recall]`.

The module-tap protocol adds two observer points per visit without changing the
oMLX installation:

- `visit_entry`: the partial block sum entering the layer (existing semantics);
- `post_attention`: the `residual` returned by `Inkling2Layer._post_attn`
  (after attention output, the 4-tap attention short convolution, and residual
  addition off a block boundary — i.e. the state from which the MLP input is
  mixed);
- `post_mlp`: the layer output returned by `Inkling2Layer._post_mlp` (the
  routed-MoE output after the MLP short convolution and residual add), which is
  also the next visit's `visit_entry` for continuing visits.

The last identity is an explicit runtime wiring invariant:
`post_mlp(v) == visit_entry(v+1)` for every visit `v` except the two loop-reset
boundaries (`v = 17 → 18`, `v = 29 → 30`) and `v = 47` (the input to the final
readout). The diagnostics module checks this exactly.

The capture overlay (`inkling2_module_tap_runtime.py`) monkeypatches
`Inkling2Layer` in memory only: it wraps the class `__call__` and provides
instance-level `_post`, `_post_compiled`, and `_post_exact` replacements that
record `post_attention` between `_post_attn` and the MLP and `post_mlp` after
`_post_mlp`. It restores the class and all instance attributes on exit. No
oMLX patch file is modified, so the eight frozen patch SHA-256 values remain
valid; the contract binds this overlay module and the unchanged patch digests.

## 3. Research questions, probes, and falsifiers

### 3.1 Attention versus MLP: which sub-block moves the formal geometry?

- **Question:** At each visit, does the attention sub-block or the routed-MoE
  sub-block change the formal-v1 geometry more, and does that split vary by
  layer, block role, loop pass, or attention type?
- **Probe:** for every visit `0..47` and every group, compare
  `visit_entry → post_attention` (attention transition),
  `post_attention → post_mlp` (MLP/MoE transition), and
  `visit_entry → post_mlp` (whole layer) using the same RMS vector distance and
  per-metric deltas now used for loop pass transitions. Also compare
  `sliding_window` (40 visits) versus `full_attention` (8 visits: layers 5, 11,
  17, 23 across their loop visits).
- **How to read it:** a layer where the attention transition dominates the MLP
  transition says the residual geometry after that layer is mostly shaped by
  attention; a layer where the MLP dominates says the routed experts dominate
  the state change. This is descriptive under the frozen final-token text
  frame, not a causal assignment.
- **Falsifier:** if both transitions are zero (or within numerical noise) for
  every visit and group, the taps do not separate the geometry and the
  sub-block claim fails.
- **Ceiling:** E1 capture/diagnostic evidence only; no mechanism claim.

### 3.2 Loop specialization across passes

- **Question:** Do loop-core layers `6..17` do different geometric work on
  passes 0, 1, and 2?
- **Probe:** for each tap, compare pass `0→1`, `1→2`, and `0→2` states for all
  12 loop-core layers across the 26 groups. Report mean/max RMS and per-metric
  deltas. Verify the built-in prelude identity: visits `6`, `18`, and `30`
  capture the identical prelude state, so all three taps' vectors at those
  visits must be identical across every group.
- **External connection:** Goodfire pools firing-rate statistics across the
  three visits of looped layers and notes that their rate cap allows a neuron
  to be loop-specialized (firing more on one pass and staying silent on
  others). Our pass-resolved formal-v1 transitions test whether the *state
  geometry* written at loop layers stabilizes across passes or keeps changing,
  which is complementary to their neuron-level view.
- **Falsifier:** pass transitions are zero for all core layers/taps; that would
  mean the loop has reached a formal-v1 fixed point on this roster and later
  passes add no geometric change.

### 3.3 Sparse attention: sliding window versus full attention

- **Question:** Do the 20 sliding-window layers and the 4 full-attention layers
  show different attention-transition geometry?
- **Critical caveat from frozen data:** the 26 opened groups contain 741
  prompts, `12,771` active tokens, with token lengths `6..51` (mean `17.235`).
  The sliding-window size is `1024`, so the sliding window **never truncates**
  any prompt in the current roster. Any difference between sliding and full
  layers in this roster is architectural (projections, log scaling, norm
  placement), not a long-range windowing effect.
- **Probe (current roster):** compare attention-transition mean RMS for the 40
  sliding-window visits vs the 8 full-attention visits, and the MLP transition
  for the same visits.
- **Probe (requires a new prompt family):** a long-context text-only roster
  with sequences longer than 1024 tokens could test whether sliding-window
  layers lose or preserve geometry when keys fall outside the window. That is a
  separate protocol and prompt family, not part of the current 26 opened
  groups.
- **Goodfire-related note:** Goodfire discusses that Qwen3.5-2B's Gated
  DeltaNet linear attention already has a privileged basis; Inkling does not
  use linear attention. Our "sparse attention" axis for Inkling is therefore
  the hybrid sliding-window/full-attention layout (plus the sparse top-8-of-128
  MoE on the MLP side), not linear attention.
- **Falsifier:** no measurable difference between sliding-window and
  full-attention transition geometry on the current roster (which would be a
  null result under a non-truncating window).

### 3.4 Neurons, experts, and sparsity: what we can and cannot see

- **What Goodfire shows:** attention can be given a privileged neuron basis;
  `3-4%` of Q/K neurons account for `90%` of L1 norm mass, and weak
  activations contribute disproportionately little.
- **What our taps see:** residual-stream states at module boundaries, not
  individual heads or neurons. We cannot directly identify Goodfire's query/key
  neurons from the tap states. A tap-level difference between
  `post_attention` and `visit_entry` is a geometry description of the whole
  attention block, not an attribution to a particular neuron or head.
- **Where we can meet it:**
  - On the MLP side, Inkling is a MoE with `128` routed experts, top-`8`, and
    `0` shared experts. A future `moe_routing` aggregate tap (router
    top-8 expert selection counts, per-layer load entropy, mean router
    weights) would let us measure expert concentration and compare it to
    Goodfire's "few units carry the mass" picture without storing per-token
    routes.
  - On the attention side, future aggregate taps of the attention gate, sink,
    and per-head norms (`gate`/`sink` are already returned to `_post_attn`) could
    test whether the attention block's geometric effect is carried by a small
    subset of heads, analogous to Goodfire's sparse neurons.
  - Goodfire's QK-neuron checkpoint is a different model (new Q/K projection
    weights trained on 2.4B tokens). Comparing it with our native oQ4e
    checkpoint would be a separate model binding and a separate protocol, not a
    weight-level transfer of their neuron dictionary.
- **Falsifier:** if MoE routing is nearly uniform and attention gate/sink
  aggregates are flat across the roster, then the "sparse unit" picture would
  not show up in our aggregate observables.

### 3.5 MLP and expert interpretation

- **Question:** Does the MLP/MoE transition show layer-specific or pass-specific
  patterns, and do those align with the per-layer module inventory
  (128 experts, `intermediate_size = 1152`, nvfp4 carriers on layers `0..19`
  and affine carriers on layers `20..23`)?
- **Probe:** compare MLP-transition RMS across the four attention-residual
  blocks (`0-5`, `6-11`, `12-17`, `18-23`) and across the two expert-carrier
  regimes (`0..19` nvfp4 vs `20..23` affine). This is a descriptive contrast of
  stored bytes/quantization regime with observed geometry change; it does not
  establish that quantization causes the difference.

## 4. Software and protocol status in this increment

Implemented payload-free software (no live model access, no authorization):

- Protocol: `protocols/measurement_contracts/neural_geometry_inkling2_module_tap_capture_protocol_v1.json`
  (canonical SHA-256 `1e466733503acb4db7656e1901cbea90aba3f68f92f5a0df0b5454132b803b77`),
  reserved run ID `pythia410m-inkling2-mini-module-tap-capture-20261227-v1`,
  all authorization flags false, flag
  `--authorize-inkling2-module-tap-capture-one-shot`.
- Taps: `visit_entry`, `post_attention`, `post_mlp`; 49 + 48 + 48 = `145`
  tap-visits per group; 26 opened groups; final readout at visit `48`; the two
  post taps are `NOT_APPLICABLE_FINAL_READOUT` at visit 48.
- Runtime overlay: `src/neural_geometry/inkling2_module_tap_runtime.py`
  (in-memory monkeypatch, reversible, no oMLX file changes).
- Capture runner: `src/neural_geometry/inkling2_module_tap_capture.py`
  (`ng-run-inkling2-module-tap-capture`), using
  `inkling2_model_atlas_capture_v2.classify_formal_v1_visit` for explicit
  `ABSTAIN_IDENTICAL_UNIT_STATES` / `ABSTAIN_CONSTANT_DISTANCE_RANKS`
  handling; no prompt text, hidden states, logits, or weights persisted.
- Diagnostics:
  `src/neural_geometry/inkling2_module_tap_diagnostics.py`
  (`ng-diagnose-inkling2-module-taps`), producing the sub-block transitions,
  loop-pass transitions, attention-kind summary, identical-prelude check, and
  cross-tap identity check described above.

The live tap capture was authorized once by the owner and executed once on the
M1 Max (`2026-12-28T00:33:03Z` → `2026-12-28T00:51:53Z`); it succeeded with
package
`inkling2-module-tap-capture-2a7d4f41-a562-4dfd-9c05-f28b7a0745a4` and the
authorization is consumed (no retry under the v1 module-tap protocol). Routine
tests use a fake layer class only.

## 7. First module-tap capture: descriptive results

These are descriptive diagnostics from the single authorized capture, not
scientific claims. `diagnostic_only: true`, `claim_upgrade: false`,
`gate_effect: "none"`. Full evidence: package
`inkling2-module-tap-capture-2a7d4f41-a562-4dfd-9c05-f28b7a0745a4`, review
[`../reviews/inkling2-module-tap-capture-result-review-2026-12-27.md`](../reviews/inkling2-module-tap-capture-result-review-2026-12-27.md).

- **Capture**: 26 opened groups × 145 tap-visits = 3,770 cells; 3,746
  `MEASURED_VECTOR`, 24 `ABSTAIN_IDENTICAL_UNIT_STATES` (visit 0
  `visit_entry` for 24 groups), 52 `NOT_APPLICABLE_FINAL_READOUT`; determinism
  `0.0`; 741 prompts; 12,771 active tokens; generation `130.084 s`.
- **Wiring invariant**: `post_mlp(v) == visit_entry(v+1)` for all 45
  continuing visits is exact (`max_absolute_difference = 0.0`).
- **Prelude identity**: `visit_entry` at visits `6/18/30` is identical
  (`0.0`), while `post_attention` (`0.850160`) and `post_mlp` (`0.494887`)
  differ — the loop passes enter layer 6 identically but diverge through loop
  messages and block context.
- **Attention vs MLP (visits 1..47, 26 groups each)**: mean attention
  transition RMS `0.044182`, mean MLP transition RMS `0.043466`, mean
  whole-layer RMS `0.058180`; attention exceeds MLP on 18 of 47 visits and MLP
  exceeds attention on 29 of 47.
- **Block roles**: prelude `1..5` attention `0.042632` vs MLP `0.048085`; loop
  core `36` visits attention `0.041525` vs MLP `0.042794`; coda `42..47`
  attention `0.061412` vs MLP `0.043651`.
- **Attention kinds (full-coverage visits only)**: sliding window (`39` visits,
  excluding partial visit 0) attention `0.048338` vs MLP `0.045022`; full
  attention (`8` visits) attention `0.023920` vs MLP `0.035882`. Architectural
  contrast only: the prompts are `6..51` tokens, far below the `1024` sliding
  window.
- **Loop passes (mean over 12 core layers)**:
  - `visit_entry`: `0.079307` (0→1), `0.088333` (1→2), `0.108667` (0→2)
  - `post_attention`: `0.085360`, `0.088455`, `0.110387`
  - `post_mlp`: `0.086480`, `0.095252`, `0.116392`
- **Visit 0**: `visit_entry` measured for only 2 groups (the answered
  prompt sets); `post_attention` and `post_mlp` measured for all 26 groups.

What these descriptive numbers indicate (to be tested, not concluded):

1. Attention and MLP both contribute substantially to formal-v1 geometry change
   at nearly every visit; neither can be dismissed as a passive residual path.
2. The post-attention state is the place where the three loop passes separate
   most cleanly from the identical layer-6 entry state.
3. On this short-prompt roster, sliding-window visits show a larger attention
   transition than full-attention visits, but the sliding window is inactive
   (`max 51` tokens vs `1024`), so this is an architectural difference, not a
   sparsity/windowing finding. A long-context prompt family is required before
   any sparse-attention claim.

## 8. Method iterations indicated by the results

- Add a long-context prompt family (>1,024 tokens) before claiming sliding-window
  sparsity effects; the current roster cannot exercise the window.
- Add MoE routing aggregate taps (top-8-of-128 selection counts, load entropy,
  mean router weights) to connect MLP-transition geometry to expert sparsity, and
  attention gate/sink aggregates to connect attention-transition geometry to head
  sparsity.
- Ingest the module-tap package into a Neural Atlas v3 read model so the
  48-visit × 3-transition map and loop-pass table are rendered beside the
  49-visit model map.
- Keep `visit_entry` abstention at visit 0 explicit; the two answer-bearing
  groups are the only ones with distinct final-token signatures, and their
  partial visit-0 results must not be averaged with abstaining groups.

## 9. Long-context and MoE-routing capture v2: first descriptive results

The owner-authorized module-tap/routing capture v2 ran once on the M1 Max on
2026-12-28 UTC and succeeded (package
`inkling2-module-tap-capture-fee7a937-72f8-4c4e-991d-c7af4b81a530`). Full
review:
[`../reviews/inkling2-module-tap-routing-capture-v2-result-review-2026-12-27.md`](../reviews/inkling2-module-tap-routing-capture-v2-result-review-2026-12-27.md).

- **Sliding window genuinely activated**: 16 prompts, `1,381–1,383` Inkling
  tokens each, `22,112` active tokens total; all exceed the `1024`-token
  window. The label is near token position ~10, ~1,370 tokens before the final
  token.
- **State taps**: `285` measured vectors, `5` visit-0
  `ABSTAIN_IDENTICAL_UNIT_STATES`, `4` not-applicable final-readout cells.
  Repeated-forward determinism `0.0`; routing identical across repeats.
- **Early sliding-window behavior**: visit-0 entry/post states are identical
  across units for the positive group (all prompts 1,382 tokens); the first
  non-identical sliding-window signal appears at `post_attention` of visit 1,
  consistent with a two-hop path (layer 0 positions within the window of the
  label → layer 1 final token). Scale fits are huge on early visits
  (`post_attention` visit 1 `1.80e6` positive, `2.63e5` control; visit 0
  control `5.92e7`), i.e. observed distances are tiny until the first
  full-attention layer (layer 5) and visits 3–4.
- **Attention vs MLP over the long-context family (full-coverage visits)**:
  - sliding window (38 full visits): attention transition mean `0.053157`,
    MLP transition mean `0.076543`, whole layer `0.086321`;
  - full attention (8 visits): attention `0.108341`, MLP `0.049618`, whole
    layer `0.115400`.
  - Per visits `2..47`: attention mean `0.062754`, MLP mean `0.071860`;
    attention exceeds MLP on `15` of `46` visits.
- **Loop passes (mean over 12 core layers)**: `visit_entry` pass 0→1 `0.131276`,
  1→2 `0.108649`, 0→2 `0.146515`; `post_attention` `0.124999`, `0.101536`,
  `0.149291`; `post_mlp` `0.141409`, `0.112395`, `0.156404`.
- **MoE routing**: `768` final-token observations (16 prompts × 48 visits),
  `6,144` top-8 selections. `119` of `128` experts are selected at least once;
  per visit `8–15` unique experts (mean `9.8125`). Every visit has at least one
  expert selected by all 16 prompts (`max_expert_selection_share = 1.0`).
  Mean top-8 weight entropy per visit `1.7511–2.0748` (near ln 8 = `2.0794`).
  Visit 0 selects the same eight experts for every prompt (`8, 32, 43, 51, 70,
  83, 95, 104`); most-selected across visits: `43` (177), `30` (164), `0`
  (131), `110` (123), `72` (119). Nine experts are never selected.
- **Wiring**: `post_mlp(v) == visit_entry(v+1)` identical over all 45
  continuing visits (`0.0`); `visits 6/18/30` `visit_entry` identical (`0.0`)
  while `post_attention` (`0.375` max) and `post_mlp` (`0.546867` max) differ
  because loop messages/block stacks differ across passes.

**Caveats.** Only two prompt groups were captured; all values are descriptive
E1 diagnostics in unnormalized formal-v1 units. The positive group's visit-0
post taps and visit-1 entry are exact-identity abstentions; the shuffled
control's visit-0 post taps are near-degenerate floating-point differences
(huge scale fits) caused by differing prompt lengths, not substantive geometry.
No mechanism, neuron-basis, sparsity, or sparse-attention claim is established.
The attention-kind contrast is architectural plus windowing under this specific
family, not an ablation.

## 5. Limits and non-claims

- The taps observe residual-stream states at module boundaries for the final
  non-padding token, text-only, batch size 1, over the 26 opened G4 v0.4
  groups. They do not observe per-head attention patterns, router rows, or
  individual neurons.
- Formal-v1 components are in their native units; RMS transition values are
  descriptive and not normalized or comparable across metrics as a single
  score.
- A difference between `post_attention` and `post_mlp` does not prove a
  mechanism, does not attribute computation to specific neurons or experts, and
  does not establish cross-model transfer with Goodfire's modified checkpoint.
- No fresh-prompt generalization (E3), replication (four `letters` groups remain
  sealed), scaling, allometry, resonance, measured operational savings, atlas
  admission, or product-readiness claim is established.
- The sliding window (`1024`) is inactive for the current prompts (max 51
  tokens); a sparse-attention claim requires a long-context prompt family.

## 6. Recommended sequence

1. Validate the module-tap software (this increment) and request the explicit
   one-shot authorization for the module-tap capture.
2. Run the authorized capture once on the M1 Max; preserve the package outside
   Git; compute diagnostics.
3. Import the module-tap package into a versioned Inkling Model Atlas read
   model (v3) with the tap transitions visible.
4. If the attention/MLP split is informative, add the next aggregate taps
   (MoE routing, AttnRes queries, gate/sink) under a new versioned protocol.
5. Separately design a long-context prompt family for sliding-window behavior,
   and only then consider a neuron-basis comparison with Goodfire's released
   checkpoint under its own model binding.
