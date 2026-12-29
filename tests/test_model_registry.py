from __future__ import annotations

from pathlib import Path

import pytest

from neural_geometry.model_registry import load_model_registry, load_model_spec, model_registry_path


def test_small_model_registry_loads_local_models() -> None:
    registry = load_model_registry(Path.cwd())

    assert set(registry) == {
        "gpt2",
        "distilgpt2",
        "pythia70m",
        "pythia160m",
        "pythia410m",
        "pythia1b",
        "pythia1_4b",
        "pythia2_8b",
        "pythia6_9b",
        "pythia12b",
        "tinyllama_1_1b_chat_v1",
        "llama4_scout_17b_16e_instruct",
    }
    assert registry["gpt2"].model_id == "openai-community/gpt2"
    assert registry["gpt2"].revision == "607a30d783dfa663caf39e06633721c8d4cfcd7e"
    assert registry["gpt2"].default_layer_indices == [0, 6, 12]
    assert registry["distilgpt2"].model_id == "distilbert/distilgpt2"
    assert registry["distilgpt2"].revision == "2290a62682d06624634c1f46a6ad5be0f47f38aa"
    assert registry["distilgpt2"].default_layer_indices == [0, 3, 6]
    assert registry["pythia70m"].model_id == "EleutherAI/pythia-70m-deduped"
    assert registry["pythia70m"].revision == "e93a9faa9c77e5d09219f6c868bfc7a1bd65593c"
    assert registry["pythia70m"].family == "gpt_neox"
    assert registry["pythia70m"].default_layer_indices == [0, 3, 6]
    assert registry["pythia160m"].model_id == "EleutherAI/pythia-160m-deduped"
    assert registry["pythia160m"].revision == "582159a2dfe3e712a8d47ae83dec95ae3bde8e7e"
    assert registry["pythia160m"].family == "gpt_neox"
    assert registry["pythia160m"].default_layer_indices == [6, 12]
    assert registry["pythia410m"].model_id == "EleutherAI/pythia-410m-deduped"
    assert registry["pythia410m"].revision == "c4fc8d586d62df497f1f9b69d66d3ca419992d3e"
    assert registry["pythia410m"].family == "gpt_neox"
    assert registry["pythia410m"].hidden_state_tensor_count == 25
    assert registry["pythia410m"].default_layer_indices == [12, 24]
    assert registry["pythia1b"].model_id == "EleutherAI/pythia-1b-deduped"
    assert registry["pythia1b"].revision == "7199d8fc61a6d565cd1f3c62bf11525b563e13b2"
    assert registry["pythia1b"].hidden_state_tensor_count == 17
    assert registry["pythia1b"].default_layer_indices == [8, 16]
    assert registry["pythia1_4b"].default_layer_indices == [12, 24]
    assert registry["pythia2_8b"].default_layer_indices == [16, 32]
    assert registry["pythia6_9b"].default_layer_indices == [16, 32]
    assert registry["pythia12b"].default_layer_indices == [18, 36]
    tinyllama = registry["tinyllama_1_1b_chat_v1"]
    assert tinyllama.model_id == "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    assert tinyllama.family == "llama_causal_lm"
    assert tinyllama.hidden_state_tensor_count == 23
    assert tinyllama.default_layer_indices == [0, 5, 11, 16, 22]
    assert tinyllama.runner == "auto_model_for_causal_lm"
    assert tinyllama.requires_auth is False
    llama_scout = registry["llama4_scout_17b_16e_instruct"]
    assert llama_scout.access == "gated_manual"
    assert llama_scout.interface == "image_text_to_text"
    assert llama_scout.runner == "llama4_conditional_generation_plan_only"
    assert llama_scout.requires_auth is True
    assert llama_scout.execution_tier == "llama_family_plan_only"


def test_load_model_spec_reports_unknown_key() -> None:
    with pytest.raises(ValueError, match="unknown model key"):
        load_model_spec(Path.cwd(), "missing")


def test_model_registry_path_rejects_traversal(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="invalid registry_id"):
        model_registry_path(tmp_path, "../private")
