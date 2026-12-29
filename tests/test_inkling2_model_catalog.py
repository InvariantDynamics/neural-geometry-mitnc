from __future__ import annotations

import copy

from neural_geometry.artifact_io import canonical_json_sha256
from neural_geometry.inkling2_model_catalog import (
    AFFINE_EXPERT_LAYER_IDS,
    CATALOG_CANONICAL_SHA256,
    CATALOG_ID,
    CATALOG_SCHEMA_VERSION,
    GLOBAL_ATTENTION_LAYER_IDS,
    IDENTICAL_PRELUDE_VISIT_INDICES,
    MODULE_FAMILY_IDS,
    NVFP4_EXPERT_LAYER_IDS,
    SLIDING_WINDOW_LAYER_IDS,
    build_inkling2_model_catalog,
    layer_visit_indices,
    validate_inkling2_model_catalog,
    visit_position,
)


def test_catalog_validates_and_freezes_entire_model_inventory() -> None:
    catalog = build_inkling2_model_catalog()
    report = validate_inkling2_model_catalog(catalog)

    assert report["valid"] is True
    assert report["errors"] == []
    assert report["canonical_sha256"] == CATALOG_CANONICAL_SHA256
    assert canonical_json_sha256(catalog) == CATALOG_CANONICAL_SHA256
    assert report["catalog_id"] == CATALOG_ID
    assert report["model_id"] == "Inkling-2-Mini-oQ4e-mtp"
    assert report["layer_count"] == 24
    assert report["visit_state_count"] == 49
    assert report["layer_visit_count"] == 48
    assert report["final_readout_index"] == 48
    assert report["global_attention_layer_ids"] == [5, 11, 17, 23]
    assert report["identical_prelude_visit_indices"] == [6, 18, 30]
    assert report["module_family_count"] == len(MODULE_FAMILY_IDS) == 14
    assert report["total_tensor_count"] == 1152
    assert report["total_stored_bytes"] == 16847362336
    assert report["scientific_claim_ready"] is False

    assert catalog["schema_version"] == CATALOG_SCHEMA_VERSION
    assert catalog["model_weights_loaded"] is False
    assert catalog["mlx_imported"] is False
    assert catalog["raw_payloads_included"] is False


def test_visit_map_covers_prelude_loop_core_coda_and_final_readout() -> None:
    catalog = build_inkling2_model_catalog()
    visits = catalog["visits"]

    assert [visit["visit_index"] for visit in visits] == list(range(49))
    assert visits[0]["block"] == "prelude"
    assert visits[5] == {
        "visit_index": 5,
        "layer_index": 5,
        "loop_pass": 0,
        "block": "prelude",
        "attention_kind": "full_attention",
        "capture_semantics": "partial_block_sum_entering_layer_visit",
        "identical_prelude_state": False,
        "duplicate_loop_start_visit": False,
    }
    for visit_index in IDENTICAL_PRELUDE_VISIT_INDICES:
        visit = visits[visit_index]
        assert visit["layer_index"] == 6
        assert visit["identical_prelude_state"] is True
        assert visit["block"] == "loop_core"
    assert visits[6]["loop_pass"] == 0
    assert visits[18]["loop_pass"] == 1
    assert visits[30]["loop_pass"] == 2
    assert visits[18]["duplicate_loop_start_visit"] is True
    assert visits[30]["duplicate_loop_start_visit"] is True
    assert visits[6]["duplicate_loop_start_visit"] is False
    assert visits[42]["layer_index"] == 18
    assert visits[42]["block"] == "coda"
    assert visits[47]["layer_index"] == 23
    assert visits[48]["block"] == "final_readout"
    assert visits[48]["layer_index"] is None
    assert visits[48]["loop_pass"] is None
    assert visits[48]["capture_semantics"] == "final_norm_output_at_visit_48"

    assert visit_position(18)["layer_index"] == 6
    assert visit_position(30)["loop_pass"] == 2
    assert layer_visit_indices(6) == [6, 18, 30]
    assert layer_visit_indices(0) == [0]
    assert layer_visit_indices(20) == [44]
    assert layer_visit_indices(23) == [47]


def test_layers_cover_attention_moe_loop_controller_and_storage() -> None:
    catalog = build_inkling2_model_catalog()
    layers = {layer["layer_index"]: layer for layer in catalog["layers"]}

    assert sorted(layers) == list(range(24))
    for layer_index in range(24):
        layer = layers[layer_index]
        assert layer["attention_kind"] == (
            "full_attention"
            if layer_index in GLOBAL_ATTENTION_LAYER_IDS
            else "sliding_window"
        )
        assert layer["has_loop_controller"] is (6 <= layer_index <= 17)
        assert layer["has_attn_input_query"] is (layer_index > 0)
        assert layer["has_mlp_input_query"] is True
        assert layer["expert_quantization"] == (
            {"bits": 4, "group_size": 16, "mode": "nvfp4"}
            if layer_index in NVFP4_EXPERT_LAYER_IDS
            else {"bits": 4, "group_size": 64, "mode": "affine"}
        )
        assert sum(layer["module_family_tensor_counts"].values()) == layer["tensor_count"]

    assert layers[0]["tensor_count"] == 24
    assert layers[1]["tensor_count"] == 25
    assert layers[5]["tensor_count"] == 33
    assert layers[6]["tensor_count"] == 28
    assert layers[11]["tensor_count"] == 36
    assert layers[23]["tensor_count"] == 33
    assert sum(layer["tensor_count"] for layer in layers.values()) == 667
    assert sum(layer["stored_bytes"] for layer in layers.values()) == 14590822400
    assert len(SLIDING_WINDOW_LAYER_IDS) == 20
    assert len(AFFINE_EXPERT_LAYER_IDS) == 4

    families = {item["family_id"]: item for item in catalog["module_families"]}
    assert families["mlp_experts"]["tensor_count"] == 144
    assert families["mlp_experts"]["stored_bytes"] == 13759434752
    assert families["loop_controller"]["tensor_count"] == 36
    assert families["dspark_mtp"]["stored_bytes"] == 635795744
    assert sum(item["stored_bytes"] for item in families.values()) == 16847362336


def test_architecture_details_match_frozen_config() -> None:
    catalog = build_inkling2_model_catalog()
    architecture = catalog["text_architecture"]
    attention = catalog["attention"]
    moe = catalog["moe"]
    quantization = catalog["quantization"]

    assert architecture["intermediate_size"] == 1152
    assert architecture["final_logit_softcapping"] == 30.0
    assert attention["num_attention_heads"] == 24
    assert attention["num_key_value_heads"] == 8
    assert attention["head_dim"] == 128
    assert attention["sliding_window_size"] == 1024
    assert attention["d_rel"] == 16
    assert moe == {
        "n_routed_experts": 128,
        "num_experts_per_tok": 8,
        "n_shared_experts": 0,
        "intermediate_size": 1152,
    }
    assert quantization["attention_projections"] == {
        "bits": 8,
        "group_size": 64,
        "mode": "affine",
    }
    assert quantization["routed_experts_nvfp4_layer_ids"] == list(range(20))
    assert quantization["routed_experts_affine_layer_ids"] == [20, 21, 22, 23]
    assert catalog["vision"]["num_hidden_layers"] == 23
    assert catalog["mtp_dspark"]["num_hidden_layers"] == 3
    assert catalog["mtp_dspark"]["target_layer_ids"] == [5, 23, 41, 48]


def test_catalog_rejects_structure_and_payload_tampering() -> None:
    base = build_inkling2_model_catalog()

    mutated_bytes = copy.deepcopy(base)
    mutated_bytes["layers"][0]["stored_bytes"] += 1
    assert "layer_stored_bytes_mismatch:0" in validate_inkling2_model_catalog(
        mutated_bytes
    )["errors"]

    missing_visit = copy.deepcopy(base)
    missing_visit["visits"] = missing_visit["visits"][:-1]
    assert "visit_state_count_mismatch" in validate_inkling2_model_catalog(
        missing_visit
    )["errors"]

    wrong_schedule = copy.deepcopy(base)
    wrong_schedule["visits"][18]["layer_index"] = 7
    assert "visit_schedule_mismatch:18" in validate_inkling2_model_catalog(
        wrong_schedule
    )["errors"]

    wrong_attention = copy.deepcopy(base)
    wrong_attention["attention"]["global_attention_layer_ids"] = [5, 11, 17]
    assert "global_attention_layer_ids_mismatch" in validate_inkling2_model_catalog(
        wrong_attention
    )["errors"]

    prohibited = copy.deepcopy(base)
    prohibited["hidden_states"] = []
    assert "prohibited_catalog_key:$.hidden_states" in validate_inkling2_model_catalog(
        prohibited
    )["errors"]

    tampered_digest = copy.deepcopy(base)
    tampered_digest["limitations"] = ["altered"]
    assert "catalog_canonical_digest_mismatch" in validate_inkling2_model_catalog(
        tampered_digest
    )["errors"]
