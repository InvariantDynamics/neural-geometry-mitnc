from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neural_geometry import inkling2_observer as observer
from neural_geometry.artifact_io import canonical_json_sha256
from neural_geometry.inkling2_model_catalog import build_inkling2_model_catalog
from neural_geometry.inkling2_module_tap_capture_v2 import (
    PROTOCOL_PATH as CAPTURE_PROTOCOL_PATH,
    ROUTING_NUM_EXPERTS,
    ROUTING_TOP_K,
    VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES,
    load_inkling2_module_tap_package_v2,
    run_capture_v2,
)
from neural_geometry.inkling2_module_tap_diagnostics_v2 import (
    ATTENTION_KINDS,
    CLAIM_UPGRADE,
    COMPUTED_FROM,
    CROSS_TAP_IDENTITY_EXCLUDED_VISITS,
    DIAGNOSTIC_ONLY,
    DIAGNOSTICS_SCHEMA_VERSION,
    GATE_EFFECT,
    IDENTICAL_PRELUDE_VISIT_INDICES,
    LIMITATIONS,
    LOOP_CORE_LAYERS,
    LOOP_TRANSITION_PAIRS,
    ROUTING_DIAGNOSTICS_SCHEMA_VERSION,
    ROUTING_LIMITATIONS,
    ROUTING_TAP_ID,
    ROUTING_TOP_EXPERTS_COUNT,
    SLIDING_WINDOW_SIZE,
    STATE_TAP_IDS,
    STATUS_ABSTAIN,
    STATUS_MEASURED,
    SUB_BLOCK_TRANSITIONS,
    TAP_IDS,
    TAP_VISIT_COUNT_PER_GROUP,
    VALIDATION_SCHEMA_VERSION,
    VECTOR_DISTANCE,
    build_module_tap_diagnostics_v2,
    main,
    validate_module_tap_diagnostics_v2,
)


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_FILE = ROOT / CAPTURE_PROTOCOL_PATH
HIDDEN_SIZE = 4
VISIT_STATE_COUNT = 49
LAYER_VISIT_COUNT = 48
PROMPT_SET_IDS = (
    "long_context_compass_cycle_v0",
    "long_context_compass_cycle_shuffled_labels_v0",
)
METRIC_NAMES = (
    "PSE_v1",
    "Spearman_fidelity",
    "LGD_v1",
    "neighbor_edge_recall",
)
SUB_BLOCK_TRANSITION_IDS = [item[0] for item in SUB_BLOCK_TRANSITIONS]


# ---------------------------------------------------------------------------
# Synthetic real-format v2 capture helpers (mirrors
# tests/test_inkling2_module_tap_capture_v2.py)
# ---------------------------------------------------------------------------


def _load_cycle_metadata() -> dict[str, tuple[int, int]]:
    metadata: dict[str, tuple[int, int]] = {}
    for position, prompt_set_id in enumerate(PROMPT_SET_IDS):
        payload = json.loads(
            (
                ROOT / "protocols" / "prompt_sets" / f"{prompt_set_id}.json"
            ).read_text(encoding="utf-8")
        )
        for item in payload["prompts"]:
            metadata[str(item["text"])] = (
                int(item["cycle_index"]),
                position,
            )
    return metadata


_CYCLE_METADATA = _load_cycle_metadata()


def _frozen_config() -> dict:
    return {
        "architectures": ["Inkling2LoopForConditionalGeneration"],
        "model_type": "inkling2_loop",
        "eos_token_id": 200006,
        "text_config": {
            "model_type": "inkling2_loop_text",
            "hidden_size": 2304,
            "num_hidden_layers": 24,
            "vocab_size": 201024,
            "unpadded_vocab_size": 200058,
            "num_attention_heads": 24,
            "num_key_value_heads": 8,
            "head_dim": 128,
            "sliding_window_size": 1024,
            "rel_extent": 1024,
            "n_layers_per_attn_res_block": 6,
            "loop_config": {
                "core_start": 6,
                "core_end": 18,
                "num_passes": 3,
                "is_varloop": False,
            },
        },
    }


def _fake_processor(*, text, padding, add_special_tokens):
    assert padding is False
    assert add_special_tokens is False
    rows = []
    for value in text:
        digest = hashlib.sha256(value.encode("utf-8")).digest()
        length = 1382 + (digest[0] % 3) - 1
        row = [digest[i % len(digest)] % 251 for i in range(length)]
        cycle_index, group_position = _CYCLE_METADATA[value]
        row[0] = cycle_index
        row[1] = group_position
        rows.append(row)
    return {"input_ids": np.asarray(rows, dtype=np.int64)}


def _fake_directory_validator(
    model_dir: Path, *, verify_digests: bool = True
) -> dict:
    return {
        "schema_version": "sno.inkling2_model_directory_validation.v1",
        "valid": True,
        "model_id": observer.MODEL_ID,
        "model_directory_outside_git": str(model_dir),
        "file_count": 15,
        "total_size_bytes": 16873811514,
        "digests_verified": verify_digests,
        "files": {},
    }


def _make_model_dir(tmp_path: Path) -> Path:
    model_dir = tmp_path / "Inkling-2-Mini-oQ4e-mtp"
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(
        json.dumps(_frozen_config()), encoding="utf-8"
    )
    return model_dir


class _FakeMLP:
    def __init__(self, layer_index: int) -> None:
        self.layer_index = layer_index
        self.calls = 0

    def route(self, x, x32=None):
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        row_sum = np.abs(arr.sum(axis=1))
        base = np.floor(row_sum * 100.0).astype(np.int64)
        offsets = (
            np.arange(ROUTING_TOP_K, dtype=np.int64) * 11
            + self.layer_index * 5
        ) % ROUTING_NUM_EXPERTS
        indices = (base[:, None] + offsets[None, :]) % ROUTING_NUM_EXPERTS
        weights = 1.0 + (
            (row_sum * 100.0)[:, None]
            + np.arange(ROUTING_TOP_K, dtype=np.float64)[None, :]
        ) % 7.0 * 0.1
        return indices.astype(np.int64), weights.astype(np.float64)

    def unreduced(self, x, x32, *, sorted_rows=False):
        if sorted_rows is not True:
            raise AssertionError("FakeMLP.unreduced must be called sorted_rows=True")
        self.calls += 1
        arr = np.asarray(x, dtype=np.float64)
        route_input = arr[:, -1, :] if arr.ndim == 3 else arr
        self.route(route_input, x32)
        return x * 0.5, x32 * 0.5, None


class _FakeLayer:
    def __init__(self, layer_index: int) -> None:
        self.layer_index = layer_index
        self.mlp = _FakeMLP(layer_index)
        self._post = self._post_impl
        self._post_compiled = self._post
        self._post_exact = self._post

    def _post_attn(self, out, gate, h_in, mlp_blocks, s2, messages=None):
        angle = 0.08 * float(self.layer_index + 1)
        cos_angle = math.cos(angle)
        sin_angle = math.sin(angle)
        residual = np.asarray(out).copy()
        residual[..., 0] = (
            out[..., 0] * cos_angle - out[..., 1] * sin_angle
        )
        residual[..., 1] = (
            out[..., 0] * sin_angle + out[..., 1] * cos_angle
        )
        x = residual + 0.0625
        return residual, x, x, s2

    def _post_mlp(self, residual, z, zw, s3, h_in, rows):
        angle = 0.01 * float(self.layer_index + 1)
        cos_angle = math.cos(angle)
        sin_angle = math.sin(angle)
        h_out = np.asarray(residual).copy()
        h_out[..., 0] = (
            residual[..., 0] * cos_angle - residual[..., 1] * sin_angle
        )
        h_out[..., 1] = (
            residual[..., 0] * sin_angle + residual[..., 1] * cos_angle
        )
        return h_out, s3

    def _post_impl(self, out, gate, h_in, mlp_blocks, s2, s3, messages=None):
        residual, x, x32, s2 = self._post_attn(
            out, gate, h_in, mlp_blocks, s2, messages
        )
        z, zw, rows = self.mlp.unreduced(x, x32, sorted_rows=True)
        h_out, s3 = self._post_mlp(residual, z, zw, s3, h_in, rows)
        return h_out, s2, s3

    def __call__(self, h, blocks, cache=None, bank=None, tau=None):
        result, _, _ = self._post_compiled(
            h, None, h, blocks, None, None, None
        )
        return result


class _FakeInklingModel:
    """Deterministic fake with 24 layers and optional visit-0 degeneracy."""

    def __init__(
        self,
        *,
        degenerate_visit0: bool = False,
    ) -> None:
        self.degenerate_visit0 = degenerate_visit0
        self.calls = 0
        self.layers = [_FakeLayer(index) for index in range(24)]
        self.schedule = observer.build_visit_schedule()
        self.language_model = self._call

    def _prompt_signal(self, ids: np.ndarray) -> np.ndarray:
        batch, length = ids.shape
        cycle_index = int(ids[0, 0]) % 8
        group_position = int(ids[0, 1]) % 2
        theta = 2.0 * math.pi * float(cycle_index) / 8.0
        h = np.empty((batch, length, HIDDEN_SIZE), dtype=np.float32)
        h[..., 0] = math.cos(theta)
        h[..., 1] = math.sin(theta)
        h[..., 2] = 0.05 * float(group_position + 1)
        h[..., 3] = 0.02 * float(group_position + 1)
        return h

    def _call(self, input_ids, *, capture_layer_ids, return_hidden):
        assert capture_layer_ids == []
        assert return_hidden is True
        self.calls += 1
        ids = np.asarray(input_ids, dtype=np.int64)
        prompt_signal = self._prompt_signal(ids)
        if self.degenerate_visit0:
            h = np.ones_like(prompt_signal)
        else:
            h = prompt_signal
        blocks = []
        for visit_index, (layer_index, _pass_index) in enumerate(
            self.schedule
        ):
            if self.degenerate_visit0 and visit_index == 1:
                h = prompt_signal
            h = self.layers[layer_index](h, blocks)
        return SimpleNamespace(hidden_states=[h * 0.5])


def _make_args(tmp_path: Path) -> argparse.Namespace:
    return argparse.Namespace(
        repo_root=ROOT,
        protocol=PROTOCOL_FILE,
        model_dir=_make_model_dir(tmp_path),
        output_dir=tmp_path / "outside" / "package",
        attempt_receipt=tmp_path / "outside" / "attempt-receipt.json",
        failure_receipt=tmp_path / "outside" / "failure-receipt.json",
        authorize_inkling2_module_tap_capture_one_shot_v2=True,
    )


def _run_fake_capture(
    tmp_path: Path,
    *,
    degenerate_visit0: bool = False,
):
    args = _make_args(tmp_path)
    fake_model = _FakeInklingModel(degenerate_visit0=degenerate_visit0)
    validation = run_capture_v2(
        args,
        model_loader=lambda _: (fake_model, _fake_processor),
        state_converter=lambda state: state,
        input_converter=lambda array: array,
        model_directory_validator=_fake_directory_validator,
    )
    return args, validation, fake_model


@pytest.fixture(scope="module")
def fake_capture(tmp_path_factory: pytest.TempPathFactory) -> dict:
    tmp_path = tmp_path_factory.mktemp("inkling2-module-tap-capture-v2")
    args, validation, model = _run_fake_capture(tmp_path)
    tap_package = load_inkling2_module_tap_package_v2(
        args.output_dir, repo_root=ROOT, protocol_path=PROTOCOL_FILE
    )
    catalog = build_inkling2_model_catalog()
    diagnostics = build_module_tap_diagnostics_v2(
        tap_package=tap_package, catalog=catalog
    )
    return {
        "args": args,
        "validation": validation,
        "model": model,
        "tap_package": tap_package,
        "catalog": catalog,
        "diagnostics": diagnostics,
    }


def _assert_transition_fields(transition: dict, expected_group_count: int) -> None:
    for field in (
        "status",
        "group_count",
        "usable_group_count",
        "excluded_group_count",
        "group_vector_rmse",
        "mean_vector_rmse",
        "max_vector_rmse",
        "per_metric_mean_absolute_delta",
        "per_metric_max_absolute_delta",
        "identical_group_count",
        "zero_delta",
    ):
        assert field in transition
    assert transition["group_count"] == expected_group_count
    assert (
        transition["usable_group_count"] + transition["excluded_group_count"]
        == expected_group_count
    )
    assert transition["status"] in (STATUS_MEASURED, STATUS_ABSTAIN)
    assert len(transition["group_vector_rmse"]) == transition["usable_group_count"]
    assert isinstance(transition["zero_delta"], bool)
    assert isinstance(transition["identical_group_count"], int)
    if transition["status"] == STATUS_MEASURED:
        assert transition["usable_group_count"] > 0
        assert math.isfinite(transition["mean_vector_rmse"])
        assert math.isfinite(transition["max_vector_rmse"])
        assert transition["mean_vector_rmse"] <= transition["max_vector_rmse"] + 1e-15
        assert set(transition["per_metric_mean_absolute_delta"]) == set(
            METRIC_NAMES
        )
        assert set(transition["per_metric_max_absolute_delta"]) == set(
            METRIC_NAMES
        )
        for value in transition["per_metric_mean_absolute_delta"].values():
            assert math.isfinite(value) and value >= 0.0
        for value in transition["per_metric_max_absolute_delta"].values():
            assert math.isfinite(value) and value >= 0.0
    else:
        assert transition["usable_group_count"] == 0
        assert transition["mean_vector_rmse"] is None
        assert transition["max_vector_rmse"] is None
        assert transition["per_metric_mean_absolute_delta"] == {}
        assert transition["per_metric_max_absolute_delta"] == {}
        assert transition["zero_delta"] is False


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


def test_builds_complete_diagnostics_structure_and_claim_posture(
    fake_capture: dict,
) -> None:
    tap_package = fake_capture["tap_package"]
    catalog = fake_capture["catalog"]
    diagnostics = fake_capture["diagnostics"]

    assert diagnostics["schema_version"] == DIAGNOSTICS_SCHEMA_VERSION
    assert diagnostics["schema_version"] == (
        "sno.inkling2_module_tap_diagnostics.v2"
    )
    assert diagnostics["diagnostic_only"] is True
    assert diagnostics["claim_upgrade"] is False
    assert diagnostics["gate_effect"] == "none"
    assert diagnostics["computed_from"] == COMPUTED_FROM
    assert diagnostics["computed_from"] == (
        "module_tap_capture_v2_package_stored_formal_v1_vectors_and_routing_"
        "aggregates"
    )
    assert diagnostics["metric_names"] == list(METRIC_NAMES)
    assert diagnostics["vector_distance"] == VECTOR_DISTANCE
    assert diagnostics["source_package_id"] == tap_package["package_id"]
    assert diagnostics["source_one_shot_run_id"] == tap_package["one_shot_run_id"]
    assert diagnostics["source_protocol_id"] == tap_package["protocol_id"]
    assert diagnostics["source_binding_id"] == "binding_module_tap_diagnostics_v2"
    assert diagnostics["group_count"] == 2
    assert diagnostics["visit_state_count"] == VISIT_STATE_COUNT == 49
    assert diagnostics["state_tap_ids"] == list(STATE_TAP_IDS)
    assert diagnostics["routing_tap_id"] == ROUTING_TAP_ID == "moe_routing"
    assert diagnostics["tap_ids"] == list(TAP_IDS)
    assert diagnostics["tap_visit_count_per_group"] == 193
    assert diagnostics["tap_visit_count_per_group"] == TAP_VISIT_COUNT_PER_GROUP
    assert diagnostics["limitations"] == LIMITATIONS
    assert len(diagnostics["limitations"]) == 5
    assert DIAGNOSTIC_ONLY is True
    assert CLAIM_UPGRADE is False
    assert GATE_EFFECT == "none"

    rebuilt = build_module_tap_diagnostics_v2(
        tap_package=tap_package, catalog=catalog
    )
    assert canonical_json_sha256(diagnostics) == canonical_json_sha256(rebuilt)


def test_context_length_summary_reports_long_context_family(
    fake_capture: dict,
) -> None:
    tap_package = fake_capture["tap_package"]
    diagnostics = fake_capture["diagnostics"]
    context = diagnostics["context_length_summary"]

    rows = sorted(
        tap_package["payloads"]["rows"], key=lambda row: row["group_id"]
    )
    all_counts = [
        count for row in rows for count in row["prompt_token_counts"]
    ]
    assert context["sliding_window_size"] == SLIDING_WINDOW_SIZE == 1024
    assert context["prompt_count"] == 16
    assert len(all_counts) == 16
    assert min(all_counts) == 1381
    assert max(all_counts) == 1383
    assert context["min_prompt_token_count"] == 1381
    assert context["max_prompt_token_count"] == 1383
    assert context["total_active_token_count"] == sum(all_counts)
    assert context["total_active_token_count"] == 22109
    assert all(count > 1024 for count in all_counts)
    assert context["sliding_window_exceeded_prompt_count"] == 16
    assert context["all_prompts_exceed_sliding_window"] is True

    per_group = context["per_group"]
    assert len(per_group) == 2
    for entry, row in zip(per_group, rows):
        assert entry["group_id"] == row["group_id"]
        assert entry["prompt_set_id"] == row["prompt_set_id"]
        assert entry["prompt_count"] == 8
        assert entry["min_prompt_token_count"] == min(row["prompt_token_counts"])
        assert entry["max_prompt_token_count"] == max(row["prompt_token_counts"])
        assert entry["active_token_count"] == sum(row["prompt_token_counts"])
        assert entry["all_prompts_exceed_sliding_window"] is True
        assert all(
            1381 <= count <= 1383 for count in row["prompt_token_counts"]
        )


def test_subblock_transitions_cover_all_visits_and_transitions(
    fake_capture: dict,
) -> None:
    diagnostics = fake_capture["diagnostics"]
    subblock = diagnostics["subblock_transitions"]
    assert len(subblock) == LAYER_VISIT_COUNT == 48
    assert [entry["visit_index"] for entry in subblock] == list(range(48))
    assert subblock[0]["attention_kind"] == "sliding_window"
    assert subblock[5]["attention_kind"] == "full_attention"
    assert subblock[47]["layer_index"] == 23
    assert subblock[47]["attention_kind"] == "full_attention"

    for visit_index, entry in enumerate(subblock):
        assert entry["visit_index"] == visit_index
        assert set(entry) == {
            "visit_index",
            "layer_index",
            "loop_pass",
            "block",
            "attention_kind",
            "transitions",
        }
        assert len(entry["transitions"]) == 3
        assert [
            transition["transition_id"] for transition in entry["transitions"]
        ] == SUB_BLOCK_TRANSITION_IDS
        for transition, (transition_id, from_tap, to_tap) in zip(
            entry["transitions"], SUB_BLOCK_TRANSITIONS
        ):
            assert transition["transition_id"] == transition_id
            assert transition["from_tap"] == from_tap
            assert transition["to_tap"] == to_tap
            assert transition["from_visit"] == visit_index
            assert transition["to_visit"] == visit_index
            _assert_transition_fields(transition, 2)
            # Default fake runtime produces measured vectors at every cell.
            assert transition["status"] == STATUS_MEASURED
            assert transition["usable_group_count"] == 2
            assert transition["excluded_group_count"] == 0
            assert transition["mean_vector_rmse"] > 0.0
            assert transition["zero_delta"] is False

    # The single visit-0 transitions are MEASURED for the default fake runtime.
    visit_0 = subblock[0]["transitions"]
    assert [t["usable_group_count"] for t in visit_0] == [2, 2, 2]


def test_subblock_transitions_abstain_when_visit_zero_is_degenerate(
    tmp_path: Path,
) -> None:
    args, _validation, _model = _run_fake_capture(
        tmp_path, degenerate_visit0=True
    )
    tap_package = load_inkling2_module_tap_package_v2(
        args.output_dir, repo_root=ROOT, protocol_path=PROTOCOL_FILE
    )
    catalog = build_inkling2_model_catalog()
    diagnostics = build_module_tap_diagnostics_v2(
        tap_package=tap_package, catalog=catalog
    )

    visit_0 = diagnostics["subblock_transitions"][0]["transitions"]
    for transition in visit_0:
        assert transition["status"] == STATUS_ABSTAIN
        assert transition["usable_group_count"] == 0
        assert transition["excluded_group_count"] == 2
        _assert_transition_fields(transition, 2)

    for row in tap_package["payloads"]["rows"]:
        for tap_id in STATE_TAP_IDS:
            assert (
                row["taps"][tap_id]["vector_status"]["0"]
                == VECTOR_STATUS_ABSTAIN_IDENTICAL_UNIT_STATES
            )

    counts = diagnostics["counts"]
    assert counts["measured_vector_count"] == 2 * 142 == 284
    assert counts["abstained_vector_count"] == 2 * 3 == 6
    assert counts["not_applicable_count"] == 4

    attention = {
        entry["attention_kind"]: entry
        for entry in diagnostics["attention_kind_summary"]
    }
    assert attention["sliding_window"]["partial_coverage_visit_indices"] == [0]
    assert attention["sliding_window"]["full_coverage_visit_count"] == 39
    assert attention["full_attention"]["partial_coverage_visit_indices"] == []
    assert attention["full_attention"]["full_coverage_visit_count"] == 8

    validation = validate_module_tap_diagnostics_v2(
        diagnostics, tap_package=tap_package, catalog=catalog
    )
    assert validation["valid"] is True
    assert validation["errors"] == []


def test_loop_pass_transitions_cover_loop_core(
    fake_capture: dict,
) -> None:
    diagnostics = fake_capture["diagnostics"]
    loop_entries = diagnostics["loop_pass_transitions"]
    assert len(loop_entries) == 12
    assert [entry["layer_index"] for entry in loop_entries] == list(
        LOOP_CORE_LAYERS
    )
    for position, entry in enumerate(loop_entries):
        layer_index = LOOP_CORE_LAYERS[position]
        assert entry["layer_index"] == layer_index
        assert entry["visit_by_pass"] == {
            "0": layer_index,
            "1": layer_index + 12,
            "2": layer_index + 24,
        }
        assert set(entry["taps"]) == set(STATE_TAP_IDS)
        for tap_id in STATE_TAP_IDS:
            transitions = entry["taps"][tap_id]
            assert len(transitions) == 3
            for transition, (from_pass, to_pass) in zip(
                transitions, LOOP_TRANSITION_PAIRS
            ):
                assert transition["from_pass"] == from_pass
                assert transition["to_pass"] == to_pass
                assert transition["from_visit"] == layer_index + 12 * from_pass
                assert transition["to_visit"] == layer_index + 12 * to_pass
                _assert_transition_fields(transition, 2)
                assert transition["status"] == STATUS_MEASURED
                assert transition["usable_group_count"] == 2

    # Layer 6 visits (6, 18, 30) are not identical in the default fake model
    # because it does not reset the residual stream at loop starts.
    for tap_id in STATE_TAP_IDS:
        for transition in loop_entries[0]["taps"][tap_id]:
            assert transition["zero_delta"] is False
            assert transition["max_vector_rmse"] > 0.0


def test_identical_prelude_check_reports_observed_differences(
    fake_capture: dict,
) -> None:
    diagnostics = fake_capture["diagnostics"]
    prelude = diagnostics["identical_prelude_check"]
    assert set(prelude) == set(STATE_TAP_IDS)
    for tap_id in STATE_TAP_IDS:
        entry = prelude[tap_id]
        assert entry["status"] == STATUS_MEASURED
        assert entry["visit_indices"] == list(
            IDENTICAL_PRELUDE_VISIT_INDICES
        )
        assert entry["visit_indices"] == [6, 18, 30]
        assert entry["group_count"] == 2
        assert entry["excluded_group_count"] == 0
        assert len(entry["group_max_absolute_difference"]) == 2
        assert entry["max_absolute_difference"] == max(
            entry["group_max_absolute_difference"]
        )
        assert entry["max_absolute_difference"] > 0.0
        # The default fake model has no loop-start prelude reset, so the
        # visits differ; the control faithfully reports non-identity.
        assert entry["identical"] is False
        assert entry["note"] == (
            "Visits 6, 18, and 30 capture the identical prelude state by "
            "construction; this is an observer invariance control."
        )
        assert (
            diagnostics["counts"]["identical_prelude_identical_by_tap"][tap_id]
            is False
        )


def test_identical_prelude_check_is_true_when_prelude_vectors_match(
    fake_capture: dict,
) -> None:
    tap_package = copy.deepcopy(fake_capture["tap_package"])
    for row in tap_package["payloads"]["rows"]:
        for tap_id in STATE_TAP_IDS:
            tap = row["taps"][tap_id]
            reference = tap["vectors"]["6"]
            assert reference is not None
            tap["vectors"]["18"] = list(reference)
            tap["vectors"]["30"] = list(reference)
    diagnostics = build_module_tap_diagnostics_v2(
        tap_package=tap_package, catalog=fake_capture["catalog"]
    )
    for tap_id in STATE_TAP_IDS:
        entry = diagnostics["identical_prelude_check"][tap_id]
        assert entry["status"] == STATUS_MEASURED
        assert entry["max_absolute_difference"] == 0.0
        assert entry["identical"] is True
        assert entry["group_max_absolute_difference"] == [0.0, 0.0]
    assert diagnostics["counts"]["identical_prelude_identical_by_tap"] == {
        "visit_entry": True,
        "post_attention": True,
        "post_mlp": True,
    }


def test_cross_tap_identity_check(fake_capture: dict) -> None:
    diagnostics = fake_capture["diagnostics"]
    cross = diagnostics["cross_tap_identity_check"]
    assert cross["status"] == STATUS_MEASURED
    assert cross["excluded_visit_indices"] == list(
        CROSS_TAP_IDENTITY_EXCLUDED_VISITS
    )
    assert cross["excluded_visit_indices"] == [17, 29, 47]
    assert cross["compared_visit_count"] == 45
    assert cross["group_count"] == 2
    assert len(cross["per_visit"]) == 45
    assert cross["max_absolute_difference"] == 0.0
    assert cross["identical"] is True
    expected_pairs = [
        (visit, visit + 1)
        for visit in range(LAYER_VISIT_COUNT)
        if visit not in CROSS_TAP_IDENTITY_EXCLUDED_VISITS
    ]
    assert [
        (item["from_visit"], item["to_visit"]) for item in cross["per_visit"]
    ] == expected_pairs
    for item in cross["per_visit"]:
        assert item["usable_group_count"] == 2
        assert item["max_absolute_difference"] == 0.0
        assert item["identical"] is True
    assert diagnostics["counts"]["cross_tap_identity_identical"] is True


def test_attention_kind_summary(fake_capture: dict) -> None:
    diagnostics = fake_capture["diagnostics"]
    attention = diagnostics["attention_kind_summary"]
    assert [entry["attention_kind"] for entry in attention] == list(
        ATTENTION_KINDS
    )
    sliding, full = attention
    assert sliding["attention_kind"] == "sliding_window"
    assert sliding["visit_count"] == 40
    assert len(sliding["visit_indices"]) == 40
    assert len(sliding["layer_indices"]) == 20
    assert sliding["full_coverage_visit_count"] == 40
    assert sliding["full_coverage_visit_indices"] == sliding["visit_indices"]
    assert sliding["partial_coverage_visit_indices"] == []

    assert full["attention_kind"] == "full_attention"
    assert full["visit_count"] == 8
    assert full["visit_indices"] == [5, 11, 17, 23, 29, 35, 41, 47]
    assert full["layer_indices"] == [5, 11, 17, 23]
    assert full["full_coverage_visit_count"] == 8
    assert full["full_coverage_visit_indices"] == full["visit_indices"]
    assert full["partial_coverage_visit_indices"] == []

    subblock = diagnostics["subblock_transitions"]
    for entry in attention:
        for field in (
            "attention_transition_mean_rmse",
            "mlp_transition_mean_rmse",
            "whole_layer_transition_mean_rmse",
        ):
            assert math.isfinite(entry[field])
            assert entry[field] > 0.0
        expected_attention = float(
            np.mean(
                [
                    subblock[visit]["transitions"][0]["mean_vector_rmse"]
                    for visit in entry["full_coverage_visit_indices"]
                ]
            )
        )
        expected_mlp = float(
            np.mean(
                [
                    subblock[visit]["transitions"][1]["mean_vector_rmse"]
                    for visit in entry["full_coverage_visit_indices"]
                ]
            )
        )
        expected_whole = float(
            np.mean(
                [
                    subblock[visit]["transitions"][2]["mean_vector_rmse"]
                    for visit in entry["full_coverage_visit_indices"]
                ]
            )
        )
        assert math.isclose(
            entry["attention_transition_mean_rmse"],
            expected_attention,
            rel_tol=0.0,
            abs_tol=1e-15,
        )
        assert math.isclose(
            entry["mlp_transition_mean_rmse"],
            expected_mlp,
            rel_tol=0.0,
            abs_tol=1e-15,
        )
        assert math.isclose(
            entry["whole_layer_transition_mean_rmse"],
            expected_whole,
            rel_tol=0.0,
            abs_tol=1e-15,
        )


def test_routing_summary_combines_groups(
    fake_capture: dict,
) -> None:
    diagnostics = fake_capture["diagnostics"]
    tap_package = fake_capture["tap_package"]
    rows = sorted(
        tap_package["payloads"]["rows"], key=lambda row: row["group_id"]
    )
    routing = diagnostics["routing_summary"]

    assert routing["schema_version"] == ROUTING_DIAGNOSTICS_SCHEMA_VERSION
    assert routing["schema_version"] == (
        "sno.inkling2_moe_routing_diagnostics.v1"
    )
    assert routing["top_k"] == ROUTING_TOP_K == 8
    assert routing["num_experts"] == ROUTING_NUM_EXPERTS == 128
    assert routing["group_count"] == 2
    assert routing["visit_count"] == 48
    assert routing["diagnostic_only"] is True
    assert routing["claim_upgrade"] is False
    assert routing["gate_effect"] == "none"
    assert routing["limitations"] == ROUTING_LIMITATIONS
    assert len(routing["limitations"]) == 2
    assert len(routing["per_visit"]) == 48

    schedule = observer.build_visit_schedule()
    for visit_index, entry in enumerate(routing["per_visit"]):
        label = f"visit {visit_index}"
        assert entry["visit_index"] == visit_index
        assert entry["layer_index"] == schedule[visit_index][0]
        assert entry["loop_pass"] == schedule[visit_index][1]
        assert entry["block"] in ("prelude", "loop_core", "coda")
        assert entry["attention_kind"] in ATTENTION_KINDS
        assert entry["prompt_observation_count"] == 16

        expected_counts = [0] * ROUTING_NUM_EXPERTS
        expected_weighted = [0.0] * ROUTING_NUM_EXPERTS
        expected_entropy = 0.0
        for row in rows:
            group_entry = row["moe_routing"]["per_visit"][str(visit_index)]
            for expert_index in range(ROUTING_NUM_EXPERTS):
                count = int(group_entry["selection_counts"][expert_index])
                expected_counts[expert_index] += count
                expected_weighted[expert_index] += (
                    float(group_entry["mean_router_weight"][expert_index])
                    * float(count)
                )
            expected_entropy += (
                float(group_entry["mean_top8_weight_entropy"])
                * float(row["prompt_count"])
            )
        expected_entropy /= 16.0
        expected_shares = [
            float(count) / 16.0 for count in expected_counts
        ]
        expected_mean_weight = [
            (expected_weighted[expert_index] / float(expected_counts[expert_index]))
            if expected_counts[expert_index] > 0
            else 0.0
            for expert_index in range(ROUTING_NUM_EXPERTS)
        ]

        selection_counts = entry["selection_counts"]
        assert len(selection_counts) == 128
        assert selection_counts == expected_counts
        assert sum(selection_counts) == 16 * 8 == 128
        assert sum(selection_counts) == entry["prompt_observation_count"] * 8

        selection_share = entry["selection_share"]
        assert len(selection_share) == 128
        assert all(math.isfinite(value) for value in selection_share)
        for expert_index in range(128):
            assert math.isclose(
                selection_share[expert_index],
                selection_counts[expert_index] / 16.0,
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
        # Each selection_share is selection_counts / prompt_observation_count,
        # so the 128 shares sum to top_k (8), not 1.
        assert math.isclose(
            sum(selection_share), float(ROUTING_TOP_K), rel_tol=0.0, abs_tol=1e-9
        )

        mean_router_weight = entry["mean_router_weight"]
        assert len(mean_router_weight) == 128
        assert all(
            math.isfinite(weight) and weight >= 0.0
            for weight in mean_router_weight
        )
        for expert_index in range(128):
            assert math.isclose(
                mean_router_weight[expert_index],
                expected_mean_weight[expert_index],
                rel_tol=1e-12,
                abs_tol=1e-15,
            )
            if selection_counts[expert_index] == 0:
                assert mean_router_weight[expert_index] == 0.0

        assert entry["unique_expert_count"] == sum(
            1 for count in selection_counts if count > 0
        )
        assert math.isclose(
            entry["max_expert_selection_share"],
            max(selection_share),
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
        assert entry["mean_top8_weight_entropy"] == expected_entropy
        assert math.isfinite(entry["mean_top8_weight_entropy"])
        assert entry["mean_top8_weight_entropy"] >= 0.0

        top_experts = entry["top_experts"]
        assert len(top_experts) == ROUTING_TOP_EXPERTS_COUNT == 10
        expected_ranking = sorted(
            range(ROUTING_NUM_EXPERTS),
            key=lambda expert_index: (-selection_counts[expert_index], expert_index),
        )[:ROUTING_TOP_EXPERTS_COUNT]
        assert [item["expert_index"] for item in top_experts] == expected_ranking
        for position, item in enumerate(top_experts):
            assert set(item) == {
                "expert_index",
                "selection_count",
                "selection_share",
                "mean_router_weight",
            }
            assert item["selection_count"] == selection_counts[item["expert_index"]]
            assert item["selection_share"] == selection_share[item["expert_index"]]
            assert (
                item["mean_router_weight"]
                == mean_router_weight[item["expert_index"]]
            )
            if position > 0:
                previous = top_experts[position - 1]
                assert (
                    -item["selection_count"],
                    item["expert_index"],
                ) > (
                    -previous["selection_count"],
                    previous["expert_index"],
                )

    columns = routing["all_visit_columns"]
    per_visit = routing["per_visit"]
    assert columns["unique_expert_count_min"] == min(
        entry["unique_expert_count"] for entry in per_visit
    )
    assert columns["unique_expert_count_max"] == max(
        entry["unique_expert_count"] for entry in per_visit
    )
    assert math.isclose(
        columns["mean_top8_weight_entropy_mean"],
        sum(entry["mean_top8_weight_entropy"] for entry in per_visit)
        / len(per_visit),
        rel_tol=0.0,
        abs_tol=1e-15,
    )
    assert columns["max_expert_selection_share_max"] == max(
        entry["max_expert_selection_share"] for entry in per_visit
    )


def test_counts(fake_capture: dict) -> None:
    counts = fake_capture["diagnostics"]["counts"]
    assert counts["state_tap_count"] == 3
    assert counts["routing_tap_count"] == 1
    assert counts["tap_count"] == 4
    assert counts["group_count"] == 2
    assert counts["prompt_count"] == 16
    assert counts["visit_state_count"] == 49
    assert counts["measured_vector_count"] == 2 * 145 == 290
    assert counts["abstained_vector_count"] == 0
    assert counts["not_applicable_count"] == 2 * 2 == 4
    assert counts["routing_observation_count"] == 2 * 8 * 48 == 768
    assert counts["subblock_visit_count"] == 48
    assert counts["subblock_transition_count"] == 144
    assert counts["loop_pass_layer_count"] == 12
    assert counts["identical_prelude_identical_by_tap"] == {
        "visit_entry": False,
        "post_attention": False,
        "post_mlp": False,
    }
    assert counts["cross_tap_identity_identical"] is True
    assert counts["sliding_window_active"] is True


def test_validation_accepts_built_diagnostics_and_rejects_tampering(
    fake_capture: dict,
) -> None:
    tap_package = fake_capture["tap_package"]
    catalog = fake_capture["catalog"]
    diagnostics = fake_capture["diagnostics"]

    report = validate_module_tap_diagnostics_v2(
        diagnostics, tap_package=tap_package, catalog=catalog
    )
    assert report == {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": True,
        "errors": [],
        "group_count": 2,
        "prompt_count": 16,
        "routing_visit_count": 48,
        "cross_tap_identity_identical": True,
        "claim_upgrade": False,
        "diagnostic_only": True,
    }

    # Tampered numeric value in a sub-block transition.
    tampered = copy.deepcopy(diagnostics)
    tampered["subblock_transitions"][0]["transitions"][0][
        "mean_vector_rmse"
    ] += 1.0
    report = validate_module_tap_diagnostics_v2(
        tampered, tap_package=tap_package, catalog=catalog
    )
    assert report["valid"] is False
    assert "diagnostics_canonical_digest_mismatch" in report["errors"]

    # Tampered claim posture.
    tampered = copy.deepcopy(diagnostics)
    tampered["claim_upgrade"] = True
    report = validate_module_tap_diagnostics_v2(
        tampered, tap_package=tap_package, catalog=catalog
    )
    assert report["valid"] is False
    assert "invalid_field:claim_upgrade" in report["errors"]

    # Tampered routing selection counts.
    tampered = copy.deepcopy(diagnostics)
    tampered["routing_summary"]["per_visit"][0]["selection_counts"][0] += 1
    report = validate_module_tap_diagnostics_v2(
        tampered, tap_package=tap_package, catalog=catalog
    )
    assert report["valid"] is False
    assert "routing_summary:0:selection_counts_total_mismatch" in report["errors"]

    # Tampered routing top_experts length.
    tampered = copy.deepcopy(diagnostics)
    tampered["routing_summary"]["per_visit"][0]["top_experts"] = (
        tampered["routing_summary"]["per_visit"][0]["top_experts"][:9]
    )
    report = validate_module_tap_diagnostics_v2(
        tampered, tap_package=tap_package, catalog=catalog
    )
    assert report["valid"] is False
    assert "routing_summary:0:invalid_top_experts" in report["errors"]

    # Tampered routing top_experts ordering.
    tampered = copy.deepcopy(diagnostics)
    top_experts = tampered["routing_summary"]["per_visit"][0]["top_experts"]
    top_experts[0], top_experts[1] = top_experts[1], top_experts[0]
    report = validate_module_tap_diagnostics_v2(
        tampered, tap_package=tap_package, catalog=catalog
    )
    assert report["valid"] is False
    assert any(
        error.startswith("routing_summary:0:top_experts:1:")
        for error in report["errors"]
    )

    # Tampered cross-tap identity.
    tampered = copy.deepcopy(diagnostics)
    tampered["cross_tap_identity_check"]["max_absolute_difference"] = 0.5
    report = validate_module_tap_diagnostics_v2(
        tampered, tap_package=tap_package, catalog=catalog
    )
    assert report["valid"] is False

    # Non-finite value.
    tampered = copy.deepcopy(diagnostics)
    tampered["subblock_transitions"][0]["transitions"][0][
        "max_vector_rmse"
    ] = float("nan")
    report = validate_module_tap_diagnostics_v2(
        tampered, tap_package=tap_package, catalog=catalog
    )
    assert report["valid"] is False
    assert any(
        error.startswith("non_finite_value:") for error in report["errors"]
    )

    # Missing required sections.
    for section in (
        "context_length_summary",
        "subblock_transitions",
        "loop_pass_transitions",
        "identical_prelude_check",
        "cross_tap_identity_check",
        "attention_kind_summary",
        "routing_summary",
        "counts",
        "limitations",
    ):
        tampered = copy.deepcopy(diagnostics)
        del tampered[section]
        report = validate_module_tap_diagnostics_v2(
            tampered, tap_package=tap_package, catalog=catalog
        )
        assert report["valid"] is False, section

    # Non-object diagnostics fails closed.
    report = validate_module_tap_diagnostics_v2(
        "not-an-object",  # type: ignore[arg-type]
        tap_package=tap_package,
        catalog=catalog,
    )
    assert report["valid"] is False
    assert "diagnostics_not_object" in report["errors"]

    # Rows in reverse order still regenerate identically (sorted by group_id).
    reordered = copy.deepcopy(tap_package)
    reordered["payloads"]["rows"].reverse()
    diagnostics_from_reordered = build_module_tap_diagnostics_v2(
        tap_package=reordered, catalog=catalog
    )
    assert canonical_json_sha256(diagnostics_from_reordered) == (
        canonical_json_sha256(diagnostics)
    )


def test_builder_rejects_malformed_inputs(fake_capture: dict) -> None:
    tap_package = fake_capture["tap_package"]
    catalog = fake_capture["catalog"]

    bad = copy.deepcopy(tap_package)
    bad["valid"] = False
    with pytest.raises(ValueError, match="valid is True"):
        build_module_tap_diagnostics_v2(tap_package=bad, catalog=catalog)

    bad = copy.deepcopy(tap_package)
    bad["payloads"]["rows"] = []
    with pytest.raises(ValueError, match="non-empty list"):
        build_module_tap_diagnostics_v2(tap_package=bad, catalog=catalog)

    bad = copy.deepcopy(tap_package)
    del bad["payloads"]["rows"][0]["taps"]["post_mlp"]
    with pytest.raises(ValueError, match="taps must be exactly"):
        build_module_tap_diagnostics_v2(tap_package=bad, catalog=catalog)

    bad = copy.deepcopy(tap_package)
    bad["payloads"]["rows"][0]["taps"]["post_mlp"]["vectors"]["0"] = None
    with pytest.raises(ValueError):
        build_module_tap_diagnostics_v2(tap_package=bad, catalog=catalog)

    bad = copy.deepcopy(tap_package)
    del bad["payloads"]["rows"][0]["moe_routing"]["per_visit"]["0"]
    with pytest.raises(ValueError, match="moe_routing.per_visit"):
        build_module_tap_diagnostics_v2(tap_package=bad, catalog=catalog)

    bad = copy.deepcopy(tap_package)
    bad["payloads"]["rows"][0]["moe_routing"]["per_visit"]["0"][
        "selection_counts"
    ] = [0] * ROUTING_NUM_EXPERTS
    with pytest.raises(ValueError, match="selection_counts total drifted"):
        build_module_tap_diagnostics_v2(tap_package=bad, catalog=catalog)

    bad_catalog = copy.deepcopy(catalog)
    bad_catalog["visits"] = bad_catalog["visits"][:-1]
    with pytest.raises(ValueError, match="catalog failed validation"):
        build_module_tap_diagnostics_v2(
            tap_package=tap_package, catalog=bad_catalog
        )

    bad_catalog = copy.deepcopy(catalog)
    bad_catalog["layers"] = bad_catalog["layers"][:-1]
    with pytest.raises(ValueError):
        build_module_tap_diagnostics_v2(
            tap_package=tap_package, catalog=bad_catalog
        )

    with pytest.raises(ValueError):
        build_module_tap_diagnostics_v2(
            tap_package=tap_package, catalog="not-a-catalog"  # type: ignore[arg-type]
        )


def test_main_prints_valid_json(
    fake_capture: dict, capsys: pytest.CaptureFixture[str]
) -> None:
    package_dir = fake_capture["args"].output_dir
    exit_code = main(
        [
            "--repo-root",
            str(ROOT),
            "--package-dir",
            str(package_dir),
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload == fake_capture["diagnostics"]
    assert payload["schema_version"] == DIAGNOSTICS_SCHEMA_VERSION
    assert payload["diagnostic_only"] is True
    assert payload["claim_upgrade"] is False
    assert payload["group_count"] == 2
    assert payload["routing_summary"]["visit_count"] == 48


def test_main_writes_output_outside_repo_and_refuses_inside_repo(
    fake_capture: dict,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    package_dir = fake_capture["args"].output_dir
    output_path = tmp_path / "diagnostics-v2.json"

    exit_code = main(
        [
            "--repo-root",
            str(ROOT),
            "--package-dir",
            str(package_dir),
            "--output",
            str(output_path),
        ]
    )
    assert exit_code == 0
    assert output_path.exists()
    payload = json.loads(output_path.read_text(encoding="utf-8"))
    assert payload == fake_capture["diagnostics"]
    assert capsys.readouterr().out == ""

    inside_repo = ROOT / "should-not-be-written-module-tap-diagnostics-v2.json"
    with pytest.raises(RuntimeError):
        main(
            [
                "--repo-root",
                str(ROOT),
                "--package-dir",
                str(package_dir),
                "--output",
                str(inside_repo),
            ]
        )
    assert not inside_repo.exists()
