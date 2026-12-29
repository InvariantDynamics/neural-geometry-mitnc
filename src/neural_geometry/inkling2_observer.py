"""Payload-free hidden-state observer for Inkling-2-Mini-oQ4e-mtp on the M1 Max.

This module defines the frozen model identity, architecture constants, visit
schedule, and formal-v1 metric extraction helpers for adapting the G4/G5
observer-frame experiment set to the MLX-quantized ``Inkling-2-Mini-oQ4e-mtp``
checkpoint served by oMLX 0.8.9 on the M1 Max.

It never imports ``mlx`` or ``omlx`` at import time, never loads model weights,
and never persists prompt text, hidden states, logits, or weights. The real MLX
caller is injected into :func:`capture_visit_states`.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np


MODEL_ID = "Inkling-2-Mini-oQ4e-mtp"
BASE_MODEL_ID = "thinkingmachines/Inkling-2-Mini"
MODEL_DIRECTORY_NAME = "Inkling-2-Mini-oQ4e-mtp"
MODEL_DIRECTORY_OUTSIDE_GIT = (
    "$OMLX_MODELS_DIR/Inkling-2-Mini-oQ4e-mtp"
)
ARCHITECTURE = "Inkling2LoopForConditionalGeneration"
MODEL_TYPE = "inkling2_loop"
TEXT_MODEL_TYPE = "inkling2_loop_text"
HIDDEN_SIZE = 2304
NUM_HIDDEN_LAYERS = 24
VOCAB_SIZE = 201024
UNPADDED_VOCAB_SIZE = 200058
EOS_TOKEN_ID = 200006
NUM_ATTENTION_HEADS = 24
NUM_KEY_VALUE_HEADS = 8
HEAD_DIM = 128
SLIDING_WINDOW_SIZE = 1024
REL_EXTENT = 1024
LAYERS_PER_ATTN_RES_BLOCK = 6
LOOP_CORE_START = 6
LOOP_CORE_END = 18
LOOP_NUM_PASSES = 3
VISIT_COUNT = 48
FINAL_READOUT_INDEX = 48
DUPLICATE_LOOP_START_VISITS = (18, 30)

OBSERVER_FRAME_ID = (
    "inkling2_loop_oq4e_partial_block_sum_final_nonpadding_token"
)
VISIT_CAPTURE_SEMANTICS = "partial_block_sum_entering_layer_visit"
FINAL_READOUT_SEMANTICS = "final_norm_output_at_visit_48"
OBSERVER_LOADER = "omlx.patches.inkling2.vlm.load"
OBSERVER_FORWARD = (
    "Model.forward(inputs, cache=None, input_embeddings=None, return_hidden=True, "
    "capture_layer_ids=<visits>)"
)

FORMAL_V1_METRIC_NAMES = (
    "PSE_v1",
    "Spearman_fidelity",
    "LGD_v1",
    "neighbor_edge_recall",
)
FORMAL_V1_LOCAL_RADIUS = 1.0
FORMAL_V1_BUILDER = (
    "neural_geometry.cyclic_sno_metric_bridge.build_full_rank_formal_v1_target_vector"
)
MIN_DISTANCE_UNITS = 3

FROZEN_MODEL_FILES = {
    ".gitattributes": {
        "sha256": "34448b82c17d60fec9b65b1f093c115ddbaadc04beb1b0140b6bfed2e012a930",
        "size_bytes": 1570,
    },
    "README.md": {
        "sha256": "0169fca4308aea7d0a972b65d654e0859276a6ed84c30cb60127395728169163",
        "size_bytes": 2258,
    },
    "chat_template.jinja": {
        "sha256": "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc",
        "size_bytes": 6868,
    },
    "config.json": {
        "sha256": "748bb4b83536f53a6088efa7c227a0ff33a0177214b306d46e6659d0ffa058a4",
        "size_bytes": 24033,
    },
    "generation_config.json": {
        "sha256": "a08737c07a65a8fdf69f7cf086576210e5aad4b241437090b26d7b0c4f7905f7",
        "size_bytes": 98,
    },
    "model-00001-of-00004.safetensors": {
        "sha256": "373cb3fc7ac7062b26c5e0b7076ababf0a1e30e645559a5459bb02bc04a9c52d",
        "size_bytes": 5077690550,
    },
    "model-00002-of-00004.safetensors": {
        "sha256": "707f7027e43c4c8fd44acc14a8809acbacea8096c13599461ab2df95367ed9fb",
        "size_bytes": 5063799732,
    },
    "model-00003-of-00004.safetensors": {
        "sha256": "913fd1e825cc296957c77ae05e0fac846ce8359dd343a36cd4bd069f87c748dc",
        "size_bytes": 5256611079,
    },
    "model-00004-of-00004.safetensors": {
        "sha256": "fefe61b2e58b41aabc44e1113c8d903aac0fb2472322eaba0bba78fc75de1ada",
        "size_bytes": 813590578,
    },
    "model.safetensors.index.json": {
        "sha256": "b4004624596ed521094a7b2c054e12687d91a85082d5cb73e8b4935b96488e7d",
        "size_bytes": 90429,
    },
    "mtp.safetensors": {
        "sha256": "7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2",
        "size_bytes": 635801416,
    },
    "processor_config.json": {
        "sha256": "d7350adce18c8be4b607f261c8f0f7eabbf720bb7aaf648a43d4f8372bbacc2d",
        "size_bytes": 461,
    },
    "special_tokens_map.json": {
        "sha256": "c16f44b3594563d82743ddb0417a2be1bfe3e2000dfad2da4b8f32554593e1a0",
        "size_bytes": 529,
    },
    "tokenizer.json": {
        "sha256": "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6",
        "size_bytes": 26178678,
    },
    "tokenizer_config.json": {
        "sha256": "bf09342d285139fd37ce10c70878af1d52cb390e9901e10248654293a80ee636",
        "size_bytes": 13235,
    },
}

FROZEN_OMLX_PATCH_SHA256 = {
    "__init__.py": "f4d7c8ae4ac63da3db541e977de00eb8a361678149e800e718dee40f978eef19",
    "model.py": "e63ae2a0b016ace94f8116ebb00f7c21408bae580f08fdc88466a4ee207643e3",
    "loader.py": "b6acaef1cb3678a0ccef6c8123937bdb88c722c6a2dd2c0280df264eafe7cbc3",
    "vlm.py": "a704df654128d385f17ff53fba17573fede7f0afce82e8dde08e02990ab6c941",
    "kernels.py": "fab6de254e9dc55f27498709eaab012df61a90c3540a8de68dda90fb5cbd2b0d",
    "processing.py": "7b8c67b4cb78dae7c7f28b1328a4e2bd38eb386ed6426929a8cfbc4415a928f6",
    "cache.py": "77d7c70689dc21504198718719c1ae9a6d718666356a9e51610edd6f35155777",
    "oq_layout.py": "40276fe6bbb46b8fbc7b703bb03526adff1b2a2aa5c0002d959cbb287e0ba559",
}

EXPECTED_RUNTIME = {
    "host_alias": "local-m1max-host",
    "address": "<local-lan-ip>",
    "hardware": "Apple M1 Max",
    "unified_memory_bytes": 34359738368,
    "macos_version": "26.2",
    "python": "3.11.18",
    "omlx": "0.8.9",
    "mlx": "0.32.5",
    "mlx_lm": "0.32.3.dev8+g0d4d3d04f",
    "mlx_vlm": "0.8.1",
    "transformers": "5.25.1",
    "numpy": "2.3.5",
    "tokenizers": "0.23.3",
    "safetensors": "0.8.0",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_visit_schedule(
    *,
    num_hidden_layers: int = NUM_HIDDEN_LAYERS,
    core_start: int = LOOP_CORE_START,
    core_end: int = LOOP_CORE_END,
    num_passes: int = LOOP_NUM_PASSES,
) -> list[tuple[int, int]]:
    """Return the ``(layer_index, loop_pass)`` schedule used by oMLX Inkling2."""
    if not (0 <= core_start < core_end <= num_hidden_layers) or num_passes < 1:
        raise ValueError("invalid Inkling2 loop configuration")
    schedule: list[tuple[int, int]] = []
    for layer in range(core_start):
        schedule.append((layer, 0))
    for pass_index in range(num_passes):
        for layer in range(core_start, core_end):
            schedule.append((layer, pass_index))
    for layer in range(core_end, num_hidden_layers):
        schedule.append((layer, 0))
    return schedule


def validate_model_config(config: Mapping[str, Any]) -> dict[str, Any]:
    """Validate the frozen Inkling2Loop text configuration pointers."""
    errors: list[str] = []
    if config.get("architectures") != [ARCHITECTURE]:
        errors.append("architecture_mismatch")
    if config.get("model_type") != MODEL_TYPE:
        errors.append("model_type_mismatch")
    if config.get("eos_token_id") != EOS_TOKEN_ID:
        errors.append("eos_token_id_mismatch")
    text = config.get("text_config")
    if not isinstance(text, Mapping):
        errors.append("missing_text_config")
        text = {}
    expected_text = {
        "model_type": TEXT_MODEL_TYPE,
        "hidden_size": HIDDEN_SIZE,
        "num_hidden_layers": NUM_HIDDEN_LAYERS,
        "vocab_size": VOCAB_SIZE,
        "unpadded_vocab_size": UNPADDED_VOCAB_SIZE,
        "num_attention_heads": NUM_ATTENTION_HEADS,
        "num_key_value_heads": NUM_KEY_VALUE_HEADS,
        "head_dim": HEAD_DIM,
        "sliding_window_size": SLIDING_WINDOW_SIZE,
        "rel_extent": REL_EXTENT,
        "n_layers_per_attn_res_block": LAYERS_PER_ATTN_RES_BLOCK,
    }
    for field, expected in expected_text.items():
        if text.get(field) != expected:
            errors.append(f"text_config_{field}_mismatch")
    loop = text.get("loop_config")
    if not isinstance(loop, Mapping):
        errors.append("missing_loop_config")
        loop = {}
    if loop.get("core_start") != LOOP_CORE_START:
        errors.append("loop_core_start_mismatch")
    if loop.get("core_end") != LOOP_CORE_END:
        errors.append("loop_core_end_mismatch")
    if loop.get("num_passes") != LOOP_NUM_PASSES:
        errors.append("loop_num_passes_mismatch")
    if loop.get("is_varloop") is not False:
        errors.append("loop_is_varloop_must_be_false")
    schedule = build_visit_schedule()
    if len(schedule) != VISIT_COUNT:
        errors.append("visit_count_mismatch")
    return {
        "schema_version": "sno.inkling2_model_config_validation.v1",
        "valid": not errors,
        "errors": sorted(set(errors)),
        "model_id": MODEL_ID,
        "architecture": ARCHITECTURE,
        "hidden_size": HIDDEN_SIZE,
        "num_hidden_layers": NUM_HIDDEN_LAYERS,
        "loop_core": {
            "core_start": LOOP_CORE_START,
            "core_end": LOOP_CORE_END,
            "num_passes": LOOP_NUM_PASSES,
        },
        "visit_count": len(schedule),
        "schedule": [[int(layer), int(pass_)] for layer, pass_ in schedule],
        "duplicate_loop_start_visits": list(DUPLICATE_LOOP_START_VISITS),
    }


def validate_model_directory(
    model_dir: Path, *, verify_digests: bool = True
) -> dict[str, Any]:
    """Validate the frozen Inkling checkpoint file roster outside Git."""
    root = Path(model_dir)
    if root.name != MODEL_DIRECTORY_NAME:
        raise ValueError("Inkling2 model directory name drifted")
    if not root.is_dir():
        raise ValueError(f"Inkling2 model directory is missing: {root}")
    errors: list[str] = []
    observed: dict[str, dict[str, Any]] = {}
    for name, frozen in sorted(FROZEN_MODEL_FILES.items()):
        path = root / name
        if not path.is_file() or path.is_symlink():
            errors.append(f"missing_or_symlink:{name}")
            continue
        size = path.stat().st_size
        if size != frozen["size_bytes"]:
            errors.append(f"size_mismatch:{name}")
        digest = sha256_file(path) if verify_digests else None
        if verify_digests and digest != frozen["sha256"]:
            errors.append(f"sha256_mismatch:{name}")
        observed[name] = {"size_bytes": size, "sha256": digest}
    if errors:
        raise ValueError("Inkling2 model directory validation failed: " + ", ".join(errors))
    return {
        "schema_version": "sno.inkling2_model_directory_validation.v1",
        "valid": True,
        "model_id": MODEL_ID,
        "model_directory_outside_git": str(root),
        "file_count": len(observed),
        "total_size_bytes": sum(item["size_bytes"] for item in observed.values()),
        "digests_verified": verify_digests,
        "files": observed,
    }


def capture_visit_states(
    text_model_call: Callable[..., Any],
    input_ids: Any,
    capture_visits: Sequence[int],
    *,
    state_converter: Callable[[Any], Any] | None = None,
) -> dict[int, np.ndarray]:
    """Call an injected Inkling2 text forward and return captured visit states.

    The real caller is ``model.language_model`` from
    ``omlx.patches.inkling2.vlm.load``. ``Model.forward`` returns an object whose
    ``hidden_states`` list contains one entry per requested capture visit plus
    the final readout output. Capture indexes ``0..47`` are layer visits;
    index ``48`` is the final-norm readout.

    MLX bfloat16 arrays cannot be converted directly by NumPy, so real MLX
    callers pass ``state_converter=lambda state: state.astype(mx.float32)``.
    """
    visits = sorted({int(visit) for visit in capture_visits})
    if not visits:
        raise ValueError("capture_visits must not be empty")
    if any(visit < 0 or visit > FINAL_READOUT_INDEX for visit in visits):
        raise ValueError("capture visits must be in 0..48")
    capture_layer_ids = [visit for visit in visits if visit < FINAL_READOUT_INDEX]
    result = text_model_call(
        input_ids, capture_layer_ids=capture_layer_ids, return_hidden=True
    )
    hidden_states = getattr(result, "hidden_states", None)
    if not isinstance(hidden_states, (list, tuple)):
        raise ValueError("Inkling2 forward did not return hidden states")
    expected_length = len(capture_layer_ids) + 1
    if len(hidden_states) != expected_length:
        raise ValueError(
            "Inkling2 hidden-state count does not match the requested captures"
        )
    def _convert(state: Any) -> np.ndarray:
        if state_converter is not None:
            state = state_converter(state)
        return np.asarray(state, dtype=np.float32)

    states: dict[int, np.ndarray] = {}
    for index, visit in enumerate(capture_layer_ids):
        states[visit] = _convert(hidden_states[index])
    if FINAL_READOUT_INDEX in visits:
        states[FINAL_READOUT_INDEX] = _convert(hidden_states[-1])
    return states


def select_observer_state(
    hidden_state: np.ndarray,
    *,
    token_position: str = "final_token",
    attention_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Select the final or penultimate observed token for each batch row."""
    array = np.asarray(hidden_state, dtype=np.float64)
    if array.ndim != 3:
        raise ValueError("hidden state must have shape [batch, tokens, hidden]")
    if not np.isfinite(array).all():
        raise ValueError("hidden state contains non-finite values")
    if attention_mask is None:
        if array.shape[0] != 1:
            raise ValueError("batch size > 1 requires an explicit attention mask")
        lengths = np.asarray([array.shape[1]], dtype=np.int64)
    else:
        mask = np.asarray(attention_mask)
        if mask.shape != array.shape[:2]:
            raise ValueError("attention mask shape does not match hidden state")
        lengths = mask.sum(axis=1).astype(np.int64)
    if token_position == "final_token":
        offsets = lengths - 1
    elif token_position == "penultimate_token":
        offsets = lengths - 2
    else:
        raise ValueError(f"unsupported token position: {token_position}")
    if (offsets < 0).any():
        raise ValueError("token position is unavailable for a prompt row")
    return array[np.arange(array.shape[0]), offsets, :]


def aggregate_unit_states(
    prompt_states: np.ndarray, prompt_set: Any
) -> tuple[np.ndarray, list[int]]:
    """Aggregate final-token vectors into distance-unit states in prompt-set order."""
    states = np.asarray(prompt_states, dtype=np.float64)
    if states.ndim != 2:
        raise ValueError("prompt states must have shape [prompts, hidden]")
    if states.shape[0] != len(prompt_set.prompt_ids):
        raise ValueError("prompt state count does not match the prompt set")
    if not np.isfinite(states).all():
        raise ValueError("prompt states contain non-finite values")
    if prompt_set.aggregation:
        if (
            prompt_set.structure_indices is None
            or prompt_set.structure_unit_indices is None
        ):
            raise ValueError("prompt set has aggregation without structure units")
        rows: list[np.ndarray] = []
        unit_indices: list[int] = []
        for unit_index in prompt_set.structure_unit_indices:
            source_rows = [
                index
                for index, structure_index in enumerate(prompt_set.structure_indices)
                if structure_index == unit_index
            ]
            if not source_rows:
                raise ValueError(f"prompt set has empty aggregation unit {unit_index}")
            rows.append(states[source_rows].mean(axis=0))
            unit_indices.append(int(unit_index))
        return np.stack(rows, axis=0), unit_indices
    structure_indices = (
        list(prompt_set.structure_indices)
        if prompt_set.structure_indices is not None
        else list(range(states.shape[0]))
    )
    return states, [int(value) for value in structure_indices]


def expected_structure_distances(prompt_set: Any) -> tuple[list[float], list[bool]]:
    """Expected graph distances and graph-distance-1 neighbor mask per pair."""
    if prompt_set.aggregation:
        structure_indices = prompt_set.structure_unit_indices
    else:
        structure_indices = prompt_set.structure_indices
    if structure_indices is None:
        structure_indices = list(range(len(prompt_set.prompt_ids)))
    structure_type = (
        prompt_set.structure["type"] if prompt_set.structure else "cycle"
    )
    if structure_type not in {"cycle", "line"}:
        raise ValueError(f"unsupported structure type: {structure_type!r}")
    unit_count = len(structure_indices)
    expected: list[float] = []
    for left in range(unit_count):
        for right in range(left + 1, unit_count):
            delta = abs(
                int(structure_indices[left]) - int(structure_indices[right])
            )
            if structure_type == "cycle":
                delta = min(delta, unit_count - delta)
            expected.append(float(delta))
    neighbor_mask = [value == 1.0 for value in expected]
    if not any(neighbor_mask) or all(neighbor_mask):
        raise ValueError(
            "formal-v1 expected distances require neighbor and non-neighbor pairs"
        )
    return expected, neighbor_mask


def formal_v1_vector_from_unit_states(
    unit_states: np.ndarray,
    prompt_set: Any,
    *,
    local_radius: float = FORMAL_V1_LOCAL_RADIUS,
) -> tuple[list[float], dict[str, Any]]:
    """Compute ``[PSE_v1, Spearman_fidelity, LGD_v1, neighbor_edge_recall]``."""
    from neural_geometry.cyclic_sno_metric_bridge import (
        build_full_rank_formal_v1_target_vector,
    )

    states = np.asarray(unit_states, dtype=np.float64)
    if states.ndim != 2 or states.shape[0] < MIN_DISTANCE_UNITS:
        raise ValueError(
            "formal-v1 metric vector requires at least three distance units"
        )
    if not np.isfinite(states).all():
        raise ValueError("unit states contain non-finite values")
    norms = np.linalg.norm(states, axis=1)
    if np.any(norms <= 0.0) or not np.isfinite(norms).all():
        raise ValueError("unit states must have nonzero finite norms")
    normalized = states / norms[:, None]
    cosine = 1.0 - normalized @ normalized.T
    np.fill_diagonal(cosine, 0.0)
    cosine = np.clip(cosine, 0.0, None)
    unit_count = int(states.shape[0])
    expected, neighbor_mask = expected_structure_distances(prompt_set)
    observed = [
        float(cosine[left, right])
        for left in range(unit_count)
        for right in range(left + 1, unit_count)
    ]
    if len(expected) != len(observed):
        raise ValueError("expected and observed distance lengths disagree")
    expected_array = np.asarray(expected, dtype=np.float64)
    observed_array = np.asarray(observed, dtype=np.float64)
    denominator = float(observed_array @ observed_array)
    if not np.isfinite(denominator) or denominator <= 0.0:
        raise ValueError("formal-v1 scale fit requires nonzero observed distances")
    scale_fit = float(expected_array @ observed_array) / denominator
    if not np.isfinite(scale_fit) or scale_fit <= 0.0:
        raise ValueError("formal-v1 scale fit must be finite and positive")
    if float(local_radius) != FORMAL_V1_LOCAL_RADIUS:
        raise ValueError("formal-v1 metric vector requires local_radius == 1.0")
    values = build_full_rank_formal_v1_target_vector(
        expected_distances=expected,
        observed_distances=observed,
        neighbor_mask=neighbor_mask,
        scale_fit=scale_fit,
        local_radius=float(local_radius),
    )
    if set(values) != set(FORMAL_V1_METRIC_NAMES):
        raise ValueError("formal-v1 metric vector keys drifted")
    vector = [float(values[name]) for name in FORMAL_V1_METRIC_NAMES]
    if not all(math.isfinite(value) for value in vector):
        raise ValueError("formal-v1 metric vector contains non-finite values")
    neighbor_pair_count = sum(1 for flag in neighbor_mask if flag)
    return vector, {
        "local_radius": float(local_radius),
        "metric_names": list(FORMAL_V1_METRIC_NAMES),
        "metrics": {name: float(values[name]) for name in FORMAL_V1_METRIC_NAMES},
        "neighbor_pair_count": int(neighbor_pair_count),
        "pair_count": len(expected),
        "scale_fit": scale_fit,
        "unit_count": unit_count,
    }


def formal_v1_vector_from_prompt_states(
    prompt_states: np.ndarray,
    prompt_set: Any,
    *,
    local_radius: float = FORMAL_V1_LOCAL_RADIUS,
) -> tuple[list[float], dict[str, Any]]:
    """Aggregate prompt states into unit states and compute the formal-v1 vector."""
    unit_states, _ = aggregate_unit_states(prompt_states, prompt_set)
    vector, metadata = formal_v1_vector_from_unit_states(
        unit_states, prompt_set, local_radius=local_radius
    )
    return vector, {**metadata, "prompt_count": int(prompt_states.shape[0])}
