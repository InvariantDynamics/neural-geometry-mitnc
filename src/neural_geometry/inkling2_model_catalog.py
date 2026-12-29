"""Payload-free architecture and module catalog for Inkling-2-Mini-oQ4e-mtp.

This module freezes the complete structural inventory of the
``Inkling-2-Mini-oQ4e-mtp`` checkpoint as metadata only. It never imports
``mlx`` or ``omlx``, never loads model weights, and never reads activations.

The catalog is derived from two frozen checkpoint metadata files whose SHA-256
digests are already bound in :mod:`neural_geometry.inkling2_observer`:

- ``config.json`` (SHA-256 ``748bb4b8...``): text, vision, MTP, and
  quantization configuration; and
- ``model.safetensors.index.json`` (SHA-256 ``b4004624...``): the 1,098-tensor
  main-weight map plus the frozen ``mtp.safetensors`` draft file.

The catalog describes structure only. It carries no measurement, no evidence
state, and no scientific claim.
"""

from __future__ import annotations

import argparse
from typing import Any, Mapping, Sequence

from neural_geometry import inkling2_observer as observer
from neural_geometry.cli_validation import emit_validation_result


CATALOG_SCHEMA_VERSION = "sno.inkling2_model_catalog.v1"
CATALOG_ID = "inkling2_mini_oq4e_mtp_model_catalog_v1"
CATALOG_CANONICAL_SHA256 = (
    "7ec110dcc71c1e069701f574c4febfe0aef9bc081571af149c93d33cf6f71ba4"
)
CATALOG_EVIDENCE_CLASS = "INKLING2_MODEL_ARCHITECTURE_METADATA_CATALOG"
CATALOG_CLAIM_CLASSIFICATION = (
    "model_architecture_catalog_not_measurement_model_or_scientific_evidence"
)
CATALOG_VALIDATION_SCHEMA_VERSION = "sno.inkling2_model_catalog_validation.v1"

CONFIG_JSON_SHA256 = "748bb4b83536f53a6088efa7c227a0ff33a0177214b306d46e6659d0ffa058a4"
WEIGHT_INDEX_SHA256 = "b4004624596ed521094a7b2c054e12687d91a85082d5cb73e8b4935b96488e7d"

D_REL = 16
INTERMEDIATE_SIZE = 1152
N_ROUTED_EXPERTS = 128
NUM_EXPERTS_PER_TOK = 8
N_SHARED_EXPERTS = 0
SCONV_KERNEL_SIZE = 4
ATTENTION_RES_BLOCK_SIZE = 6
LOOP_GATE_RANK = 64
MODEL_MAX_LENGTH = 1048576
FINAL_LOGIT_SOFTCAPPING = 30.0
LOG_SCALING_N_FLOOR = 8192
LOG_SCALING_ALPHA = 0.1
QK_L2_CLIP_THRESHOLD = 22.627416997969522
REL_L2_CLIP_THRESHOLD = 8.0
RMS_NORM_EPS = 1e-06
MLP_GATE_SOFTCAP = 4.0
MLP_UP_SOFTCAP = 25.0
ROUTE_SCALE = 8.0
USE_GATE_BIAS = True
USE_VALUE_NORM_NO_GAMMA = True
Q_BIAS = False
O_BIAS = False

GLOBAL_ATTENTION_LAYER_IDS = (5, 11, 17, 23)
SLIDING_WINDOW_LAYER_IDS = tuple(
    layer for layer in range(observer.NUM_HIDDEN_LAYERS) if layer not in GLOBAL_ATTENTION_LAYER_IDS
)
PRELUDE_LAYER_IDS = tuple(range(0, observer.LOOP_CORE_START))
LOOP_CORE_LAYER_IDS = tuple(range(observer.LOOP_CORE_START, observer.LOOP_CORE_END))
CODA_LAYER_IDS = tuple(range(observer.LOOP_CORE_END, observer.NUM_HIDDEN_LAYERS))
IDENTICAL_PRELUDE_VISIT_INDICES = (6, 18, 30)
DUPLICATE_LOOP_START_VISITS = observer.DUPLICATE_LOOP_START_VISITS

ATTENTION_RES_BLOCKS = (
    (0, 1, 2, 3, 4, 5),
    (6, 7, 8, 9, 10, 11),
    (12, 13, 14, 15, 16, 17),
    (18, 19, 20, 21, 22, 23),
)

VISION_CONFIG = {
    "model_type": "inkling2_vision",
    "text_hidden_size": 2304,
    "temporal_patch_size": 2,
    "native_patch_size": 20,
    "adapter_merge_size": 2,
    "projection_hidden_dim": 4096,
    "projector_bias": False,
    "hidden_size": 1024,
    "num_hidden_layers": 23,
    "num_attention_heads": 16,
    "mlp_ratio": 4.0,
    "posemb_grid_size": 32,
    "layer_norm_eps": 1e-05,
}

MTP_DSPARK_CONFIG = {
    "hidden_size": 2304,
    "num_hidden_layers": 3,
    "num_attention_heads": 24,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "intermediate_size": 9216,
    "max_position_embeddings": 1048576,
    "torch_dtype": "bfloat16",
    "q_bias": False,
    "o_bias": False,
    "rms_norm_eps": 1e-06,
    "rope_theta": 1000000.0,
    "local_layer_ids": [0, 2],
    "sliding_window_size": 1024,
    "block_size": 8,
    "markov_rank": 256,
    "markov_head_type": "rnn_hidden",
    "target_layer_ids": [5, 23, 41, 48],
}

QUANTIZATION_ATTENTION = {"bits": 8, "group_size": 64, "mode": "affine"}
QUANTIZATION_EMBED_AND_HEAD = {"bits": 8, "group_size": 64, "mode": "affine"}
QUANTIZATION_EXPERTS_NVFP4 = {"bits": 4, "group_size": 16, "mode": "nvfp4"}
QUANTIZATION_EXPERTS_AFFINE = {"bits": 4, "group_size": 64, "mode": "affine"}
NVFP4_EXPERT_LAYER_IDS = tuple(range(0, 20))
AFFINE_EXPERT_LAYER_IDS = tuple(range(20, 24))
QUANTIZATION_LABEL = (
    "oQ4e mixed precision (oMLX v0.8.1); 26.389B total / 3.4B active; "
    "4.915 bits/weight LM+vision (5.047 incl. DSpark)"
)

MTP_SOURCE_FILE = "mtp.safetensors"
MAIN_SAFETENSORS_FILES = (
    "model-00001-of-00004.safetensors",
    "model-00002-of-00004.safetensors",
    "model-00003-of-00004.safetensors",
    "model-00004-of-00004.safetensors",
)
MAIN_MODEL_SAFETENSORS_TENSOR_COUNT = 1098
MAIN_MODEL_SAFETENSORS_STORED_BYTES = 16211566592
DSPARK_MTP_TENSOR_COUNT = 54
DSPARK_MTP_STORED_BYTES = 635795744
TOTAL_TENSOR_COUNT = 1152
TOTAL_STORED_BYTES = 16847362336
WEIGHT_INDEX_DECLARED_TOTAL_SIZE = 16211691939
DTYPE_TENSOR_COUNTS = {"BF16": 834, "F32": 172, "U32": 106, "U8": 40}

MODULE_FAMILY_SPECS = (
    {
        "family_id": "embedding",
        "label": "Token embedding and embedding norm",
        "scope": "global",
        "tensor_count": 4,
        "stored_bytes": 492111360,
        "tensor_patterns": ["model.embed.", "model.embed_norm.weight"],
        "description": "8-bit affine embedding table plus embedding RMSNorm.",
    },
    {
        "family_id": "final_readout",
        "label": "Final Attention-Residual query and final norm",
        "scope": "global",
        "tensor_count": 2,
        "stored_bytes": 13824,
        "tensor_patterns": ["model.final_input.query", "model.norm.weight"],
        "description": "Final `AttnResQuery` over the block stack plus final RMSNorm readout.",
    },
    {
        "family_id": "lm_head",
        "label": "Language-model head",
        "scope": "global",
        "tensor_count": 3,
        "stored_bytes": 492106752,
        "tensor_patterns": ["lm_head."],
        "description": "8-bit affine vocabulary projection with softcapping and padding mask.",
    },
    {
        "family_id": "vision_tower",
        "label": "Inkling2 vision tower (outside the text visit schedule)",
        "scope": "global",
        "tensor_count": 422,
        "stored_bytes": 636512256,
        "tensor_patterns": ["vision_tower."],
        "description": "23-layer vision backbone with input/output projections; not observed by the text-only observer frame.",
    },
    {
        "family_id": "attention_residual_query",
        "label": "Attention-Residual input queries",
        "scope": "per_layer",
        "tensor_count": 47,
        "stored_bytes": 506880,
        "tensor_patterns": ["model.layers.N.attn_input.query", "model.layers.N.mlp_input.query"],
        "description": "Per-layer attention and MLP inputs that mix the prior block stack; layer 0 has no `attn_input.query`.",
    },
    {
        "family_id": "attention_core",
        "label": "Attention projections, relative bias, gates, and sinks",
        "scope": "per_layer",
        "tensor_count": 288,
        "stored_bytes": 687725568,
        "tensor_patterns": [
            "model.layers.N.attn.in_proj.*",
            "model.layers.N.attn.q_proj.*",
            "model.layers.N.attn.k_proj.*",
            "model.layers.N.attn.v_proj.*",
            "model.layers.N.attn.o_proj.*",
            "model.layers.N.attn.k_conv",
            "model.layers.N.attn.v_conv",
            "model.layers.N.attn.k_static",
            "model.layers.N.attn.v_static",
            "model.layers.N.attn.q_scale",
            "model.layers.N.attn.r_scale",
            "model.layers.N.attn.rel_proj",
        ],
        "description": "Sliding-window layers use fused `in_proj`; global layers (5, 11, 17, 23) use separate q/k/v projections.",
    },
    {
        "family_id": "attention_norm",
        "label": "Attention input normalization",
        "scope": "per_layer",
        "tensor_count": 32,
        "stored_bytes": 147456,
        "tensor_patterns": [
            "model.layers.N.attn_norm.weight",
            "model.layers.N.q_input_norm.weight",
            "model.layers.N.k_input_norm.weight",
            "model.layers.N.v_input_norm.weight",
        ],
        "description": "One RMSNorm on sliding-window layers; three input RMSNorms on global attention layers.",
    },
    {
        "family_id": "attention_conv",
        "label": "Short convolution after attention",
        "scope": "per_layer",
        "tensor_count": 24,
        "stored_bytes": 442368,
        "tensor_patterns": ["model.layers.N.attn_conv"],
        "description": "Depthwise short convolution of kernel size 4 on every layer.",
    },
    {
        "family_id": "mlp_router",
        "label": "MoE router",
        "scope": "per_layer",
        "tensor_count": 48,
        "stored_bytes": 28323840,
        "tensor_patterns": ["model.layers.N.mlp.router_weight", "model.layers.N.mlp.router_bias"],
        "description": "Top-8 routing over 128 routed experts with route scale 8.0.",
    },
    {
        "family_id": "mlp_experts",
        "label": "Routed MoE experts and shared expert stack",
        "scope": "per_layer",
        "tensor_count": 144,
        "stored_bytes": 13759434752,
        "tensor_patterns": [
            "model.layers.N.mlp.experts.w13.*",
            "model.layers.N.mlp.experts.w2.*",
        ],
        "description": "128 routed experts, 0 shared experts; nvfp4 carriers on layers 0-19 and affine 4-bit carriers on layers 20-23.",
    },
    {
        "family_id": "mlp_conv",
        "label": "Short convolution after MLP",
        "scope": "per_layer",
        "tensor_count": 24,
        "stored_bytes": 442368,
        "tensor_patterns": ["model.layers.N.mlp_conv"],
        "description": "Depthwise short convolution of kernel size 4 on every layer.",
    },
    {
        "family_id": "mlp_norm",
        "label": "MLP input normalization",
        "scope": "per_layer",
        "tensor_count": 24,
        "stored_bytes": 110592,
        "tensor_patterns": ["model.layers.N.mlp_norm.weight"],
        "description": "One RMSNorm before the routed expert stack on every layer.",
    },
    {
        "family_id": "loop_controller",
        "label": "Loop message and gate controllers",
        "scope": "loop_core_layers",
        "tensor_count": 36,
        "stored_bytes": 113688576,
        "tensor_patterns": [
            "model.layers.N.loop_message.query",
            "model.layers.N.loop_down",
            "model.layers.N.loop_gain_forget",
        ],
        "description": "Present on the 12 loop-core layers 6-17; rank-64 message and gain/forget controllers used after the first pass.",
    },
    {
        "family_id": "dspark_mtp",
        "label": "DSpark multi-token prediction draft (separate mtp.safetensors)",
        "scope": "separate_file",
        "tensor_count": 54,
        "stored_bytes": 635795744,
        "tensor_patterns": [
            "layers.0.*..layers.2.*",
            "markov_head.*",
            "norm.weight",
            "mask_embed",
            "fuse_weight",
        ],
        "description": "Three draft layers, RNN-hidden Markov head (rank 256, block size 8), and fusion tensors in `mtp.safetensors`.",
    },
)

MODULE_FAMILY_IDS = tuple(spec["family_id"] for spec in MODULE_FAMILY_SPECS)

GLOBAL_COMPONENT_IDS = (
    "embedding",
    "final_readout",
    "lm_head",
    "vision_tower",
    "dspark_mtp",
)

PROHIBITED_CATALOG_KEYS = (
    "prompt_text",
    "prompts",
    "top_tokens",
    "raw_logits",
    "logits",
    "activations",
    "hidden_states",
    "tensors",
    "distance_matrix",
    "distance_matrices",
    "metric_arrays",
    "model_output",
    "model_outputs",
    "model_weights",
    "wandb_payload",
)

# Tensor/byte inventory per layer, derived from the frozen weight headers.
# Every row records the per-family tensor counts; stored bytes come from the
# declared dtype/group layout.
_LAYER_TENSOR_COUNTS = {
    "sliding_window": {
        "attention_residual_query": 2,
        "attention_core": 11,
        "attention_norm": 1,
        "attention_conv": 1,
        "mlp_router": 2,
        "mlp_experts": 6,
        "mlp_conv": 1,
        "mlp_norm": 1,
    },
    "global_attention": {
        "attention_residual_query": 2,
        "attention_core": 17,
        "attention_norm": 3,
        "attention_conv": 1,
        "mlp_router": 2,
        "mlp_experts": 6,
        "mlp_conv": 1,
        "mlp_norm": 1,
    },
    "loop_controller": 3,
}
_LAYER_STORED_BYTES = {
    0: 603174528,
    1: 603183744,
    2: 603183744,
    3: 603183744,
    4: 603183744,
    5: 603368064,
    6: 612657792,
    7: 612657792,
    8: 612657792,
    9: 612657792,
    10: 612657792,
    11: 612842112,
    12: 612657792,
    13: 612657792,
    14: 612657792,
    15: 612657792,
    16: 612657792,
    17: 612842112,
    18: 603183744,
    19: 603183744,
    20: 603182720,
    21: 603182720,
    22: 603182720,
    23: 603367040,
}


def layer_block_role(layer_index: int) -> str:
    """Return the structural block role of one of the 24 text layers."""
    if layer_index < observer.LOOP_CORE_START:
        return "prelude"
    if layer_index < observer.LOOP_CORE_END:
        return "loop_core"
    return "coda"


def attention_kind(layer_index: int) -> str:
    """Return ``sliding_window`` or ``full_attention`` for one text layer."""
    return "full_attention" if layer_index in GLOBAL_ATTENTION_LAYER_IDS else "sliding_window"


def visit_position(visit_index: int) -> dict[str, Any]:
    """Return the schedule position of a visit state (0..48).

    Visits ``0..47`` are layer visits; ``48`` is the final-norm readout.
    """
    if not 0 <= int(visit_index) <= observer.FINAL_READOUT_INDEX:
        raise ValueError("visit index must be in 0..48")
    visit = int(visit_index)
    if visit == observer.FINAL_READOUT_INDEX:
        return {
            "visit_index": visit,
            "layer_index": None,
            "loop_pass": None,
            "block": "final_readout",
            "attention_kind": None,
            "capture_semantics": "final_norm_output_at_visit_48",
        }
    schedule = observer.build_visit_schedule()
    layer_index, loop_pass = schedule[visit]
    if visit < observer.LOOP_CORE_START:
        block = "prelude"
    elif visit < observer.LOOP_CORE_END + (
        observer.LOOP_CORE_END - observer.LOOP_CORE_START
    ) * (observer.LOOP_NUM_PASSES - 1):
        block = "loop_core"
    else:
        block = "coda"
    if visit in IDENTICAL_PRELUDE_VISIT_INDICES:
        capture_semantics = "prelude_state_captured_identically_at_loop_start"
    else:
        capture_semantics = observer.VISIT_CAPTURE_SEMANTICS
    return {
        "visit_index": visit,
        "layer_index": int(layer_index),
        "loop_pass": int(loop_pass),
        "block": block,
        "attention_kind": attention_kind(int(layer_index)),
        "capture_semantics": capture_semantics,
    }


def layer_visit_indices(layer_index: int) -> list[int]:
    """Return every visit index whose schedule position is ``layer_index``."""
    if not 0 <= int(layer_index) < observer.NUM_HIDDEN_LAYERS:
        raise ValueError("layer index must be in 0..23")
    layer = int(layer_index)
    return [
        index
        for index, (scheduled_layer, _pass_index) in enumerate(observer.build_visit_schedule())
        if scheduled_layer == layer
    ]


def _layer_module_family_tensor_counts(layer_index: int) -> dict[str, int]:
    kind = "global_attention" if layer_index in GLOBAL_ATTENTION_LAYER_IDS else "sliding_window"
    counts = dict(_LAYER_TENSOR_COUNTS[kind])
    if layer_index == 0:
        # Layer 0 has no `attn_input.query` because no block stack precedes it.
        counts["attention_residual_query"] -= 1
    if layer_index in LOOP_CORE_LAYER_IDS:
        counts["loop_controller"] = _LAYER_TENSOR_COUNTS["loop_controller"]
    return dict(sorted(counts.items()))


def build_inkling2_model_catalog() -> dict[str, Any]:
    """Build the deterministic payload-free Inkling-2-Mini model catalog."""
    layers: list[dict[str, Any]] = []
    for layer_index in range(observer.NUM_HIDDEN_LAYERS):
        visits = layer_visit_indices(layer_index)
        family_counts = _layer_module_family_tensor_counts(layer_index)
        layers.append(
            {
                "layer_index": layer_index,
                "block_role": layer_block_role(layer_index),
                "attention_res_block": layer_index // ATTENTION_RES_BLOCK_SIZE,
                "attention_kind": attention_kind(layer_index),
                "loop_passes": sorted(
                    {int(_pass) for _layer, _pass in (
                        observer.build_visit_schedule()[visit] for visit in visits
                    )}
                ),
                "visit_indices": visits,
                "has_loop_controller": layer_index in LOOP_CORE_LAYER_IDS,
                "has_attn_input_query": layer_index > 0,
                "has_mlp_input_query": True,
                "module_family_tensor_counts": family_counts,
                "tensor_count": int(sum(family_counts.values())),
                "stored_bytes": int(_LAYER_STORED_BYTES[layer_index]),
                "expert_quantization": (
                    dict(QUANTIZATION_EXPERTS_NVFP4)
                    if layer_index in NVFP4_EXPERT_LAYER_IDS
                    else dict(QUANTIZATION_EXPERTS_AFFINE)
                ),
            }
        )

    visits: list[dict[str, Any]] = []
    for visit_index in range(observer.VISIT_COUNT + 1):
        position = visit_position(visit_index)
        position["identical_prelude_state"] = visit_index in IDENTICAL_PRELUDE_VISIT_INDICES
        position["duplicate_loop_start_visit"] = (
            visit_index in DUPLICATE_LOOP_START_VISITS
        )
        visits.append(position)

    global_components = []
    for spec in MODULE_FAMILY_SPECS:
        if spec["scope"] in {"global", "separate_file"}:
            global_components.append(
                {
                    "component_id": spec["family_id"],
                    "label": spec["label"],
                    "tensor_count": spec["tensor_count"],
                    "stored_bytes": spec["stored_bytes"],
                    "tensor_patterns": list(spec["tensor_patterns"]),
                    "description": spec["description"],
                }
            )

    catalog: dict[str, Any] = {
        "schema_version": CATALOG_SCHEMA_VERSION,
        "catalog_id": CATALOG_ID,
        "evidence_class": CATALOG_EVIDENCE_CLASS,
        "claim_classification": CATALOG_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "raw_payloads_included": False,
        "model_weights_loaded": False,
        "mlx_imported": False,
        "model_identity": {
            "model_id": observer.MODEL_ID,
            "base_model_id": observer.BASE_MODEL_ID,
            "model_directory_name": observer.MODEL_DIRECTORY_NAME,
            "model_directory_outside_git": observer.MODEL_DIRECTORY_OUTSIDE_GIT,
            "architecture": observer.ARCHITECTURE,
            "model_type": observer.MODEL_TYPE,
            "text_model_type": observer.TEXT_MODEL_TYPE,
            "quantization_label": QUANTIZATION_LABEL,
            "checkpoint_file_count": len(observer.FROZEN_MODEL_FILES),
            "checkpoint_total_size_bytes": sum(
                int(item["size_bytes"]) for item in observer.FROZEN_MODEL_FILES.values()
            ),
            "config_json_sha256": CONFIG_JSON_SHA256,
            "weight_index_sha256": WEIGHT_INDEX_SHA256,
            "observer_frame_id": observer.OBSERVER_FRAME_ID,
            "host_alias": observer.EXPECTED_RUNTIME["host_alias"],
            "host_address": observer.EXPECTED_RUNTIME["address"],
            "hardware": observer.EXPECTED_RUNTIME["hardware"],
            "runtime": dict(observer.EXPECTED_RUNTIME),
            "omlx_patch_file_sha256": dict(observer.FROZEN_OMLX_PATCH_SHA256),
        },
        "text_architecture": {
            "hidden_size": observer.HIDDEN_SIZE,
            "num_hidden_layers": observer.NUM_HIDDEN_LAYERS,
            "vocab_size": observer.VOCAB_SIZE,
            "unpadded_vocab_size": observer.UNPADDED_VOCAB_SIZE,
            "eos_token_id": observer.EOS_TOKEN_ID,
            "intermediate_size": INTERMEDIATE_SIZE,
            "model_max_length": MODEL_MAX_LENGTH,
            "rms_norm_eps": RMS_NORM_EPS,
            "sconv_kernel_size": SCONV_KERNEL_SIZE,
            "n_layers_per_attn_res_block": ATTENTION_RES_BLOCK_SIZE,
            "attn_res_normalize_values": True,
            "final_logit_softcapping": FINAL_LOGIT_SOFTCAPPING,
            "mlp_gate_softcap": MLP_GATE_SOFTCAP,
            "mlp_up_softcap": MLP_UP_SOFTCAP,
            "route_scale": ROUTE_SCALE,
            "use_gate_bias": USE_GATE_BIAS,
            "use_value_norm_no_gamma": USE_VALUE_NORM_NO_GAMMA,
            "q_bias": Q_BIAS,
            "o_bias": O_BIAS,
        },
        "loop": {
            "num_hidden_layers": observer.NUM_HIDDEN_LAYERS,
            "core_start": observer.LOOP_CORE_START,
            "core_end": observer.LOOP_CORE_END,
            "num_passes": observer.LOOP_NUM_PASSES,
            "is_varloop": False,
            "gate_rank": LOOP_GATE_RANK,
            "visit_count": observer.VISIT_COUNT,
            "final_readout_index": observer.FINAL_READOUT_INDEX,
            "prelude_layer_ids": list(PRELUDE_LAYER_IDS),
            "loop_core_layer_ids": list(LOOP_CORE_LAYER_IDS),
            "coda_layer_ids": list(CODA_LAYER_IDS),
            "identical_prelude_visit_indices": list(IDENTICAL_PRELUDE_VISIT_INDICES),
            "duplicate_loop_start_visits": list(DUPLICATE_LOOP_START_VISITS),
            "attention_res_block_size": ATTENTION_RES_BLOCK_SIZE,
            "attention_res_blocks": [
                {
                    "block_index": index,
                    "layer_ids": list(layer_ids),
                    "block_role": layer_block_role(layer_ids[0]),
                }
                for index, layer_ids in enumerate(ATTENTION_RES_BLOCKS)
            ],
        },
        "attention": {
            "num_attention_heads": observer.NUM_ATTENTION_HEADS,
            "num_key_value_heads": observer.NUM_KEY_VALUE_HEADS,
            "head_dim": observer.HEAD_DIM,
            "swa_num_attention_heads": observer.NUM_ATTENTION_HEADS,
            "swa_num_key_value_heads": observer.NUM_KEY_VALUE_HEADS,
            "swa_head_dim": observer.HEAD_DIM,
            "sliding_window_size": observer.SLIDING_WINDOW_SIZE,
            "rel_extent": observer.REL_EXTENT,
            "d_rel": D_REL,
            "log_scaling_n_floor": LOG_SCALING_N_FLOOR,
            "log_scaling_alpha": LOG_SCALING_ALPHA,
            "qk_l2_clip_threshold": QK_L2_CLIP_THRESHOLD,
            "rel_l2_clip_threshold": REL_L2_CLIP_THRESHOLD,
            "global_attention_layer_ids": list(GLOBAL_ATTENTION_LAYER_IDS),
            "sliding_window_layer_ids": list(SLIDING_WINDOW_LAYER_IDS),
            "global_attention_layer_count": len(GLOBAL_ATTENTION_LAYER_IDS),
            "sliding_window_layer_count": len(SLIDING_WINDOW_LAYER_IDS),
        },
        "moe": {
            "n_routed_experts": N_ROUTED_EXPERTS,
            "num_experts_per_tok": NUM_EXPERTS_PER_TOK,
            "n_shared_experts": N_SHARED_EXPERTS,
            "intermediate_size": INTERMEDIATE_SIZE,
        },
        "vision": dict(VISION_CONFIG),
        "mtp_dspark": {
            **dict(MTP_DSPARK_CONFIG),
            "source_file": MTP_SOURCE_FILE,
            "tensor_count": DSPARK_MTP_TENSOR_COUNT,
            "stored_bytes": DSPARK_MTP_STORED_BYTES,
        },
        "quantization": {
            "label": QUANTIZATION_LABEL,
            "attention_projections": dict(QUANTIZATION_ATTENTION),
            "embedding_and_lm_head": dict(QUANTIZATION_EMBED_AND_HEAD),
            "routed_experts_nvfp4_layer_ids": list(NVFP4_EXPERT_LAYER_IDS),
            "routed_experts_nvfp4": dict(QUANTIZATION_EXPERTS_NVFP4),
            "routed_experts_affine_layer_ids": list(AFFINE_EXPERT_LAYER_IDS),
            "routed_experts_affine": dict(QUANTIZATION_EXPERTS_AFFINE),
            "effective_bits_per_weight_label": (
                "4.915 bits/weight LM+vision; 5.047 bits/weight including the DSpark draft"
            ),
        },
        "module_families": [
            dict(spec)
            for spec in MODULE_FAMILY_SPECS
        ],
        "global_components": global_components,
        "layers": layers,
        "visits": visits,
        "storage_summary": {
            "main_model_safetensors_files": list(MAIN_SAFETENSORS_FILES),
            "main_model_tensor_count": MAIN_MODEL_SAFETENSORS_TENSOR_COUNT,
            "main_model_stored_bytes": MAIN_MODEL_SAFETENSORS_STORED_BYTES,
            "weight_index_declared_total_size": WEIGHT_INDEX_DECLARED_TOTAL_SIZE,
            "dspark_mtp_file": MTP_SOURCE_FILE,
            "dspark_mtp_tensor_count": DSPARK_MTP_TENSOR_COUNT,
            "dspark_mtp_stored_bytes": DSPARK_MTP_STORED_BYTES,
            "total_tensor_count": TOTAL_TENSOR_COUNT,
            "total_stored_bytes": TOTAL_STORED_BYTES,
            "checkpoint_file_count": len(observer.FROZEN_MODEL_FILES),
            "checkpoint_total_size_bytes": sum(
                int(item["size_bytes"]) for item in observer.FROZEN_MODEL_FILES.values()
            ),
            "dtype_tensor_counts": dict(DTYPE_TENSOR_COUNTS),
        },
        "source_bindings": [
            {
                "source_binding_id": "source_config_json",
                "artifact": "config.json",
                "sha256": CONFIG_JSON_SHA256,
                "used_for": [
                    "text_architecture",
                    "attention",
                    "moe",
                    "loop",
                    "vision",
                    "mtp_dspark",
                    "quantization",
                ],
            },
            {
                "source_binding_id": "source_weight_index",
                "artifact": "model.safetensors.index.json",
                "sha256": WEIGHT_INDEX_SHA256,
                "used_for": [
                    "module_families",
                    "layers",
                    "storage_summary",
                    "dspark_mtp",
                ],
            },
            {
                "source_binding_id": "source_observer_constants",
                "artifact": "src/neural_geometry/inkling2_observer.py",
                "sha256": None,
                "used_for": [
                    "model_identity",
                    "checkpoint_file_digests",
                    "runtime_binding",
                    "visit_schedule",
                ],
            },
        ],
        "limitations": [
            "The catalog describes architecture and stored tensor inventory only; it is not a measurement, evidence, or scientific claim.",
            "Stored bytes reflect the oQ4e quantized checkpoint layout (packed U32/U8 tensors), not a full-precision parameter count.",
            "The DSpark draft (mtp.safetensors) and vision tower are outside the 48-visit text observer schedule.",
            "Per-visit measurement evidence is bound separately by the Neural Atlas Inkling-2-Mini model-atlas read model.",
        ],
    }
    return catalog


def _prohibited_key_paths(
    value: Any, *, prohibited_keys: set[str], path: str = "$"
) -> list[str]:
    found: list[str] = []
    if isinstance(value, Mapping):
        for key, item in value.items():
            next_path = f"{path}.{key}"
            if str(key).lower() in prohibited_keys:
                found.append(next_path)
            found.extend(
                _prohibited_key_paths(
                    item, prohibited_keys=prohibited_keys, path=next_path
                )
            )
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found.extend(
                _prohibited_key_paths(
                    item, prohibited_keys=prohibited_keys, path=f"{path}[{index}]"
                )
            )
    return found


def validate_inkling2_model_catalog(catalog: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the catalog fail-closed against the frozen model structure."""
    errors: list[str] = []
    if not isinstance(catalog, Mapping):
        raise ValueError("Inkling2 model catalog must be a JSON object")

    expected_fixed = {
        "schema_version": CATALOG_SCHEMA_VERSION,
        "catalog_id": CATALOG_ID,
        "evidence_class": CATALOG_EVIDENCE_CLASS,
        "claim_classification": CATALOG_CLAIM_CLASSIFICATION,
        "scientific_claim_ready": False,
        "raw_payloads_included": False,
        "model_weights_loaded": False,
        "mlx_imported": False,
    }
    for field, expected in expected_fixed.items():
        if catalog.get(field) != expected:
            errors.append(f"invalid_catalog_field:{field}")

    identity = catalog.get("model_identity")
    if not isinstance(identity, Mapping):
        errors.append("missing_model_identity")
        identity = {}
    for field, expected in (
        ("model_id", observer.MODEL_ID),
        ("base_model_id", observer.BASE_MODEL_ID),
        ("architecture", observer.ARCHITECTURE),
        ("model_type", observer.MODEL_TYPE),
        ("text_model_type", observer.TEXT_MODEL_TYPE),
        ("checkpoint_file_count", len(observer.FROZEN_MODEL_FILES)),
        ("config_json_sha256", CONFIG_JSON_SHA256),
        ("weight_index_sha256", WEIGHT_INDEX_SHA256),
        ("observer_frame_id", observer.OBSERVER_FRAME_ID),
        ("host_address", observer.EXPECTED_RUNTIME["address"]),
    ):
        if identity.get(field) != expected:
            errors.append(f"model_identity_mismatch:{field}")

    text = catalog.get("text_architecture")
    if not isinstance(text, Mapping):
        errors.append("missing_text_architecture")
        text = {}
    for field, expected in (
        ("hidden_size", observer.HIDDEN_SIZE),
        ("num_hidden_layers", observer.NUM_HIDDEN_LAYERS),
        ("vocab_size", observer.VOCAB_SIZE),
        ("unpadded_vocab_size", observer.UNPADDED_VOCAB_SIZE),
        ("eos_token_id", observer.EOS_TOKEN_ID),
        ("intermediate_size", INTERMEDIATE_SIZE),
        ("n_layers_per_attn_res_block", ATTENTION_RES_BLOCK_SIZE),
    ):
        if text.get(field) != expected:
            errors.append(f"text_architecture_mismatch:{field}")

    loop = catalog.get("loop")
    if not isinstance(loop, Mapping):
        errors.append("missing_loop")
        loop = {}
    expected_loop = {
        "core_start": observer.LOOP_CORE_START,
        "core_end": observer.LOOP_CORE_END,
        "num_passes": observer.LOOP_NUM_PASSES,
        "is_varloop": False,
        "gate_rank": LOOP_GATE_RANK,
        "visit_count": observer.VISIT_COUNT,
        "final_readout_index": observer.FINAL_READOUT_INDEX,
        "prelude_layer_ids": list(PRELUDE_LAYER_IDS),
        "loop_core_layer_ids": list(LOOP_CORE_LAYER_IDS),
        "coda_layer_ids": list(CODA_LAYER_IDS),
        "identical_prelude_visit_indices": list(IDENTICAL_PRELUDE_VISIT_INDICES),
        "duplicate_loop_start_visits": list(DUPLICATE_LOOP_START_VISITS),
        "attention_res_block_size": ATTENTION_RES_BLOCK_SIZE,
    }
    for field, expected in expected_loop.items():
        if loop.get(field) != expected:
            errors.append(f"loop_mismatch:{field}")
    blocks = loop.get("attention_res_blocks")
    if blocks != [
        {
            "block_index": index,
            "layer_ids": list(layer_ids),
            "block_role": layer_block_role(layer_ids[0]),
        }
        for index, layer_ids in enumerate(ATTENTION_RES_BLOCKS)
    ]:
        errors.append("attention_res_blocks_mismatch")

    attention = catalog.get("attention")
    if not isinstance(attention, Mapping):
        errors.append("missing_attention")
        attention = {}
    if attention.get("global_attention_layer_ids") != list(GLOBAL_ATTENTION_LAYER_IDS):
        errors.append("global_attention_layer_ids_mismatch")
    if attention.get("sliding_window_layer_ids") != list(SLIDING_WINDOW_LAYER_IDS):
        errors.append("sliding_window_layer_ids_mismatch")
    for field, expected in (
        ("num_attention_heads", observer.NUM_ATTENTION_HEADS),
        ("num_key_value_heads", observer.NUM_KEY_VALUE_HEADS),
        ("head_dim", observer.HEAD_DIM),
        ("sliding_window_size", observer.SLIDING_WINDOW_SIZE),
        ("rel_extent", observer.REL_EXTENT),
        ("d_rel", D_REL),
    ):
        if attention.get(field) != expected:
            errors.append(f"attention_mismatch:{field}")

    moe = catalog.get("moe")
    if not isinstance(moe, Mapping):
        errors.append("missing_moe")
        moe = {}
    for field, expected in (
        ("n_routed_experts", N_ROUTED_EXPERTS),
        ("num_experts_per_tok", NUM_EXPERTS_PER_TOK),
        ("n_shared_experts", N_SHARED_EXPERTS),
        ("intermediate_size", INTERMEDIATE_SIZE),
    ):
        if moe.get(field) != expected:
            errors.append(f"moe_mismatch:{field}")

    if catalog.get("vision") != VISION_CONFIG:
        errors.append("vision_config_mismatch")
    mtp = catalog.get("mtp_dspark")
    if not isinstance(mtp, Mapping):
        errors.append("missing_mtp_dspark")
        mtp = {}
    for field, expected in MTP_DSPARK_CONFIG.items():
        if mtp.get(field) != expected:
            errors.append(f"mtp_dspark_mismatch:{field}")
    if mtp.get("tensor_count") != DSPARK_MTP_TENSOR_COUNT or mtp.get(
        "stored_bytes"
    ) != DSPARK_MTP_STORED_BYTES:
        errors.append("mtp_dspark_storage_mismatch")

    families = catalog.get("module_families")
    if not isinstance(families, list):
        errors.append("missing_module_families")
        families = []
    family_ids = [str(item.get("family_id")) for item in families if isinstance(item, Mapping)]
    if tuple(family_ids) != MODULE_FAMILY_IDS or len(family_ids) != len(set(family_ids)):
        errors.append("module_family_ids_mismatch")
    family_bytes = sum(
        int(item.get("stored_bytes", 0)) for item in families if isinstance(item, Mapping)
    )
    if family_bytes != TOTAL_STORED_BYTES:
        errors.append("module_family_stored_bytes_mismatch")

    layers = catalog.get("layers")
    if not isinstance(layers, list):
        errors.append("missing_layers")
        layers = []
    if len(layers) != observer.NUM_HIDDEN_LAYERS:
        errors.append("layer_count_mismatch")
    layer_bytes_total = 0
    layer_tensor_total = 0
    for index, layer in enumerate(layers):
        if not isinstance(layer, Mapping):
            errors.append(f"layer_not_object:{index}")
            continue
        layer_index = layer.get("layer_index")
        if layer_index != index:
            errors.append(f"layer_index_mismatch:{index}")
            continue
        expected_counts = _layer_module_family_tensor_counts(index)
        if layer.get("module_family_tensor_counts") != expected_counts:
            errors.append(f"layer_family_counts_mismatch:{index}")
        if layer.get("tensor_count") != sum(expected_counts.values()):
            errors.append(f"layer_tensor_count_mismatch:{index}")
        if layer.get("stored_bytes") != _LAYER_STORED_BYTES[index]:
            errors.append(f"layer_stored_bytes_mismatch:{index}")
        if layer.get("attention_kind") != attention_kind(index):
            errors.append(f"layer_attention_kind_mismatch:{index}")
        if layer.get("block_role") != layer_block_role(index):
            errors.append(f"layer_block_role_mismatch:{index}")
        if layer.get("visit_indices") != layer_visit_indices(index):
            errors.append(f"layer_visit_indices_mismatch:{index}")
        if layer.get("has_loop_controller") is not (index in LOOP_CORE_LAYER_IDS):
            errors.append(f"layer_loop_controller_mismatch:{index}")
        expected_expert_quantization = (
            QUANTIZATION_EXPERTS_NVFP4
            if index in NVFP4_EXPERT_LAYER_IDS
            else QUANTIZATION_EXPERTS_AFFINE
        )
        if layer.get("expert_quantization") != expected_expert_quantization:
            errors.append(f"layer_expert_quantization_mismatch:{index}")
        layer_bytes_total += int(layer.get("stored_bytes", 0))
        layer_tensor_total += int(layer.get("tensor_count", 0))
    if layer_bytes_total != 14590822400:
        errors.append("layer_stored_bytes_total_mismatch")
    if layer_tensor_total != 667:
        errors.append("layer_tensor_total_mismatch")

    visits = catalog.get("visits")
    if not isinstance(visits, list):
        errors.append("missing_visits")
        visits = []
    if len(visits) != observer.VISIT_COUNT + 1:
        errors.append("visit_state_count_mismatch")
    schedule = observer.build_visit_schedule()
    for visit_index, visit in enumerate(visits):
        if not isinstance(visit, Mapping):
            errors.append(f"visit_not_object:{visit_index}")
            continue
        if visit.get("visit_index") != visit_index:
            errors.append(f"visit_index_mismatch:{visit_index}")
            continue
        if visit_index == observer.FINAL_READOUT_INDEX:
            expected_position = visit_position(visit_index)
            if (
                visit.get("layer_index") is not None
                or visit.get("loop_pass") is not None
                or visit.get("block") != "final_readout"
                or visit.get("attention_kind") is not None
                or visit.get("capture_semantics") != "final_norm_output_at_visit_48"
            ):
                errors.append("final_readout_position_mismatch")
        else:
            scheduled_layer, scheduled_pass = schedule[visit_index]
            if (
                visit.get("layer_index") != int(scheduled_layer)
                or visit.get("loop_pass") != int(scheduled_pass)
                or visit.get("attention_kind") != attention_kind(int(scheduled_layer))
            ):
                errors.append(f"visit_schedule_mismatch:{visit_index}")
        if visit.get("identical_prelude_state") is not (
            visit_index in IDENTICAL_PRELUDE_VISIT_INDICES
        ):
            errors.append(f"visit_identical_prelude_mismatch:{visit_index}")
        if visit.get("duplicate_loop_start_visit") is not (
            visit_index in DUPLICATE_LOOP_START_VISITS
        ):
            errors.append(f"visit_duplicate_loop_start_mismatch:{visit_index}")

    storage = catalog.get("storage_summary")
    if not isinstance(storage, Mapping):
        errors.append("missing_storage_summary")
        storage = {}
    for field, expected in (
        ("main_model_tensor_count", MAIN_MODEL_SAFETENSORS_TENSOR_COUNT),
        ("main_model_stored_bytes", MAIN_MODEL_SAFETENSORS_STORED_BYTES),
        ("weight_index_declared_total_size", WEIGHT_INDEX_DECLARED_TOTAL_SIZE),
        ("dspark_mtp_tensor_count", DSPARK_MTP_TENSOR_COUNT),
        ("dspark_mtp_stored_bytes", DSPARK_MTP_STORED_BYTES),
        ("total_tensor_count", TOTAL_TENSOR_COUNT),
        ("total_stored_bytes", TOTAL_STORED_BYTES),
        ("checkpoint_file_count", len(observer.FROZEN_MODEL_FILES)),
        (
            "checkpoint_total_size_bytes",
            sum(int(item["size_bytes"]) for item in observer.FROZEN_MODEL_FILES.values()),
        ),
        ("dtype_tensor_counts", dict(DTYPE_TENSOR_COUNTS)),
    ):
        if storage.get(field) != expected:
            errors.append(f"storage_summary_mismatch:{field}")
    if sum(int(value) for value in DTYPE_TENSOR_COUNTS.values()) != TOTAL_TENSOR_COUNT:
        errors.append("dtype_tensor_count_total_mismatch")

    prohibited = set(PROHIBITED_CATALOG_KEYS)
    for path in _prohibited_key_paths(catalog, prohibited_keys=prohibited):
        errors.append(f"prohibited_catalog_key:{path}")

    from neural_geometry.artifact_io import canonical_json_sha256

    observed_digest = canonical_json_sha256(dict(catalog))
    if observed_digest != CATALOG_CANONICAL_SHA256:
        errors.append("catalog_canonical_digest_mismatch")

    return {
        "schema_version": CATALOG_VALIDATION_SCHEMA_VERSION,
        "valid": not errors,
        "errors": sorted(set(errors)),
        "catalog_id": catalog.get("catalog_id"),
        "canonical_sha256": observed_digest,
        "model_id": identity.get("model_id"),
        "layer_count": len(layers),
        "visit_state_count": len(visits),
        "layer_visit_count": sum(
            1 for visit in visits if isinstance(visit, Mapping) and visit.get("layer_index") is not None
        ),
        "final_readout_index": observer.FINAL_READOUT_INDEX,
        "global_attention_layer_ids": list(GLOBAL_ATTENTION_LAYER_IDS),
        "sliding_window_layer_ids": list(SLIDING_WINDOW_LAYER_IDS),
        "identical_prelude_visit_indices": list(IDENTICAL_PRELUDE_VISIT_INDICES),
        "module_family_count": len(families),
        "total_tensor_count": storage.get("total_tensor_count"),
        "total_stored_bytes": storage.get("total_stored_bytes"),
        "scientific_claim_ready": False,
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Build and validate the payload-free Inkling-2-Mini model catalog "
            "without accessing the model or MLX."
        )
    )
    parser.parse_args(argv)
    report = validate_inkling2_model_catalog(build_inkling2_model_catalog())
    emit_validation_result(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
