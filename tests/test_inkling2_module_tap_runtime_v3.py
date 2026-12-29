from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neural_geometry import inkling2_observer as observer
from neural_geometry.inkling2_module_tap_runtime_v2 import InklingModuleTapSessionV2
from neural_geometry.inkling2_module_tap_runtime_v3 import (
    AGGREGATE_TAP_IDS,
    ATTENTION_OUTPUT_TAP_ID,
    ATTENTION_PROJECT_TAP_ID,
    EXPERT_ROUTE_OUTPUTS_TAP_ID,
    EXPERT_ROUTE_WEIGHTS_TAP_ID,
    EXPERT_TOP_K,
    FINAL_READOUT_INDEX,
    HEAD_COUNT,
    HEAD_DIM,
    INTERMEDIATE_SIZE,
    KV_HEAD_COUNT,
    MLP_ACTIVATION_ROWS_TAP_ID,
    MOE_ROUTING_TAP_ID,
    MODULE_TAP_RUNTIME_SCHEMA_VERSION,
    REL_EXTENT,
    STATE_TAP_IDS,
    TAP_IDS,
    InklingModuleTapSessionV3,
    _final_activation_rows,
    _final_route_outputs,
    _final_route_weights,
)


ROOT = Path(__file__).resolve().parents[1]
HIDDEN_SIZE = 4
TOKEN_LENGTH = 3
FINAL_TOKEN_INDEX = TOKEN_LENGTH - 1
INPUT_IDS = np.asarray([[1, 2, 3]], dtype=np.int64)
PERMUTATION = np.array([5, 0, 7, 2, 4, 1, 6, 3], dtype=np.int64)
NEW_TAP_KEYS = (
    ATTENTION_PROJECT_TAP_ID,
    ATTENTION_OUTPUT_TAP_ID,
    EXPERT_ROUTE_OUTPUTS_TAP_ID,
    EXPERT_ROUTE_WEIGHTS_TAP_ID,
    MLP_ACTIVATION_ROWS_TAP_ID,
)


def _softcapped_swiglu(gate, up, gcap, ucap, scale=None):
    gate_array = np.asarray(gate, dtype=np.float32)
    up_array = np.asarray(up, dtype=np.float32)
    if scale is not None:
        factor = np.asarray(scale, dtype=np.float32)
        gate_array = gate_array * factor
        up_array = up_array * factor
    return (gate_array + 0.5 * up_array).astype(np.float32)


def _route_indices(layer_index: int, token_index: int) -> np.ndarray:
    return (((layer_index * 7 + token_index * 13) + np.arange(8) * 5) % 128).astype(
        np.int64
    )


def _route_weights(layer_index: int, token_index: int) -> np.ndarray:
    return (
        1.0 + 0.01 * (np.arange(8) + token_index) + 0.001 * layer_index
    ).astype(np.float64)


def _route_output(
    layer_index: int, token_index: int, route_index: int
) -> np.ndarray:
    return np.array(
        [
            1.0
            + 0.01 * layer_index
            + 0.1 * token_index
            + 0.001 * route_index
            + float(j)
            for j in range(HIDDEN_SIZE)
        ],
        dtype=np.float32,
    )


def _gate_row(
    layer_index: int, token_index: int, route_index: int
) -> np.ndarray:
    return (
        np.linspace(
            0.1 + 0.001 * layer_index,
            0.2 + 0.001 * layer_index,
            INTERMEDIATE_SIZE,
            dtype=np.float32,
        )
        + 0.0001 * (token_index * 8 + route_index)
    ).astype(np.float32)


def _up_row(layer_index: int, token_index: int, route_index: int) -> np.ndarray:
    return (
        np.linspace(
            0.3 + 0.001 * layer_index,
            0.4 + 0.001 * layer_index,
            INTERMEDIATE_SIZE,
            dtype=np.float32,
        )
        + 0.0002 * (token_index * 8 + route_index)
    ).astype(np.float32)


def _expected_activation(
    layer_index: int, token_index: int, route_index: int
) -> np.ndarray:
    gate = _gate_row(layer_index, token_index, route_index)
    up = _up_row(layer_index, token_index, route_index)
    return _softcapped_swiglu(gate[None, :], up[None, :], 4.0, 25.0, None)[0]


class _FakeTextModel:
    def __init__(self, layers, *, extra_hidden_states: bool = False) -> None:
        self.layers = list(layers)
        self.schedule = observer.build_visit_schedule()
        self.extra_hidden_states = extra_hidden_states

    def __call__(self, input_ids, *, capture_layer_ids, return_hidden):
        if capture_layer_ids != []:
            raise AssertionError("runtime requests no capture_layer_ids")
        if return_hidden is not True:
            raise AssertionError("runtime requests return_hidden")
        h = np.ones((1, input_ids.shape[1], HIDDEN_SIZE), dtype=np.float32)
        h = h + 0.01 * np.asarray(input_ids, dtype=np.float32)[:, :, None]
        blocks: list = []
        for layer_index, _pass_index in self.schedule:
            layer = self.layers[layer_index % len(self.layers)]
            h = layer(h, blocks)
        if self.extra_hidden_states:
            return SimpleNamespace(hidden_states=[h * 0.5, h * 0.5])
        return SimpleNamespace(hidden_states=[h * 0.5])


class _FakeMLP:
    def __init__(self, layer_index, *, sorted_rows=True, multiple_swiglu_calls=False):
        self.layer_index = layer_index
        self.sorted_rows = sorted_rows
        self.multiple_swiglu_calls = multiple_swiglu_calls

    def route(self, x, x32=None):
        array = np.asarray(x, dtype=np.float32)
        if array.ndim == 1:
            array = array[None, :]
        flat = array.reshape(-1, array.shape[-1])
        indices = np.stack(
            [_route_indices(self.layer_index, t) for t in range(flat.shape[0])]
        )
        weights = np.stack(
            [_route_weights(self.layer_index, t) for t in range(flat.shape[0])]
        )
        return indices, weights

    def unreduced(self, x, x32, *, sorted_rows=False):
        assert sorted_rows is True
        array = np.asarray(x, dtype=np.float32)
        if array.ndim == 1:
            array = array[None, :]
        flat = array.reshape(-1, array.shape[-1])
        token_count = flat.shape[0]
        self.route(flat, None)
        route_outputs = np.stack(
            [
                _route_output(self.layer_index, token_count - 1, k)
                for k in range(EXPERT_TOP_K)
            ]
        )
        gate_rows = np.stack(
            [
                _gate_row(self.layer_index, token_count - 1, k)
                for k in range(EXPERT_TOP_K)
            ]
        )
        up_rows = np.stack(
            [
                _up_row(self.layer_index, token_count - 1, k)
                for k in range(EXPERT_TOP_K)
            ]
        )
        weights = _route_weights(self.layer_index, token_count - 1).reshape(
            1, 1, EXPERT_TOP_K
        )
        if self.sorted_rows:
            inverse = np.argsort(PERMUTATION)
            z_sorted = route_outputs[inverse].reshape(
                EXPERT_TOP_K, 1, HIDDEN_SIZE
            )
            activation_sorted = _softcapped_swiglu(
                gate_rows[inverse], up_rows[inverse], 4.0, 25.0, None
            )
            if self.multiple_swiglu_calls:
                _softcapped_swiglu(
                    gate_rows[inverse], up_rows[inverse], 4.0, 25.0, None
                )
            return z_sorted, weights, PERMUTATION
        activation = _softcapped_swiglu(gate_rows, up_rows, 4.0, 25.0, None)
        if self.multiple_swiglu_calls:
            _softcapped_swiglu(gate_rows, up_rows, 4.0, 25.0, None)
        return route_outputs, weights, None


class _FakeLayer:
    def __init__(
        self,
        layer_index,
        *,
        sorted_rows=True,
        multiple_swiglu_calls=False,
        pre_shape_bug=None,
    ):
        self.layer_index = layer_index
        self.pre_shape_bug = pre_shape_bug
        self.mlp = _FakeMLP(
            layer_index,
            sorted_rows=sorted_rows,
            multiple_swiglu_calls=multiple_swiglu_calls,
        )
        self._post = self._post_impl
        self._post_compiled = self._post
        self._post_exact = self._post

    def _pre(self, h, blocks, ks, vs, tau=None, messages=None):
        b, length, _ = h.shape
        base = float(np.asarray(h, dtype=np.float32).sum())
        q = np.full(
            (b, HEAD_COUNT, length, HEAD_DIM),
            0.01 * (self.layer_index + 1),
            dtype=np.float32,
        )
        q = q + np.arange(HEAD_COUNT, dtype=np.float32).reshape(1, 24, 1, 1) * 0.001
        q = q + base * 1e-5
        k = np.full(
            (b, KV_HEAD_COUNT, length, HEAD_DIM),
            0.02 * (self.layer_index + 1),
            dtype=np.float32,
        )
        v = np.full(
            (b, KV_HEAD_COUNT, length, HEAD_DIM),
            0.03 * (self.layer_index + 1),
            dtype=np.float32,
        )
        rel = np.zeros((b, length, HEAD_COUNT, REL_EXTENT), dtype=np.float32)
        gate = np.full(
            (b, length, HEAD_COUNT * HEAD_DIM),
            0.001 * (self.layer_index + 1),
            dtype=np.float32,
        )
        sink = np.full(
            (b, length, HEAD_COUNT),
            -0.5 - 0.001 * self.layer_index,
            dtype=np.float32,
        )
        if self.pre_shape_bug == "q_heads":
            q = q[:, : HEAD_COUNT - 1]
        elif self.pre_shape_bug == "rel_extent":
            rel = rel[..., : REL_EXTENT // 2]
        elif self.pre_shape_bug == "gate_width":
            gate = gate[..., :HEAD_COUNT]
        return q, k, v, rel, gate, sink, ks, vs, h

    def _post_attn(self, out, gate, h_in, mlp_blocks, s2, messages=None):
        residual = np.asarray(h_in, dtype=np.float32) + 0.25
        x = residual + 1.0
        return residual, x, x, s2

    def _post_mlp(self, residual, z, zw, s3, h_in, rows):
        return np.asarray(residual, dtype=np.float32) + 0.5, s3

    def _post_impl(self, out, gate, h_in, mlp_blocks, s2, s3, messages=None):
        residual, x, x32, s2 = self._post_attn(
            out, gate, h_in, mlp_blocks, s2, messages
        )
        z, zw, rows = self.mlp.unreduced(x, x32, sorted_rows=True)
        h_out, s3 = self._post_mlp(residual, z, zw, s3, h_in, rows)
        return h_out, s2, s3

    def __call__(self, h, blocks, cache=None, bank=None, tau=None):
        q, k, v, rel, gate, sink, ks, vs, h_n = self._pre(
            h, blocks, None, None, None, None
        )
        out = np.zeros(
            (h.shape[0], HEAD_COUNT, h.shape[2], HEAD_DIM), dtype=np.float32
        )
        result, _, _ = self._post_compiled(
            out, gate, h, blocks, None, None, None
        )
        return result


def _assert_final_token_values(capture, layers, *, sorted_rows):
    schedule = observer.build_visit_schedule()
    for visit in range(FINAL_READOUT_INDEX):
        layer_index, _pass_index = schedule[visit]
        entry = capture[visit]
        pre = entry[ATTENTION_PROJECT_TAP_ID]
        assert set(pre) == {"q", "k", "v", "rel", "gate", "sink"}
        assert pre["q"].shape == (HEAD_COUNT, HEAD_DIM)
        assert pre["k"].shape == (KV_HEAD_COUNT, TOKEN_LENGTH, HEAD_DIM)
        assert pre["v"].shape == (KV_HEAD_COUNT, TOKEN_LENGTH, HEAD_DIM)
        assert pre["rel"].shape == (HEAD_COUNT, REL_EXTENT)
        assert pre["gate"].shape == (HEAD_COUNT * HEAD_DIM,)
        assert pre["sink"].shape == (HEAD_COUNT,)
        output = entry[ATTENTION_OUTPUT_TAP_ID]
        assert set(output) == {"out", "gate"}
        assert output["out"].shape == (HEAD_COUNT, HEAD_DIM)
        assert output["gate"].shape == (HEAD_COUNT * HEAD_DIM,)
        assert entry[MOE_ROUTING_TAP_ID]["expert_indices"] == [
            int(value) for value in _route_indices(layer_index, FINAL_TOKEN_INDEX)
        ]
        expected_outputs = np.stack(
            [
                _route_output(layer_index, FINAL_TOKEN_INDEX, k)
                for k in range(EXPERT_TOP_K)
            ]
        )
        assert np.array_equal(entry[EXPERT_ROUTE_OUTPUTS_TAP_ID], expected_outputs)
        assert entry[EXPERT_ROUTE_WEIGHTS_TAP_ID] == [
            float(value)
            for value in _route_weights(layer_index, FINAL_TOKEN_INDEX)
        ]
        expected_activation = np.stack(
            [
                _expected_activation(layer_index, FINAL_TOKEN_INDEX, k)
                for k in range(EXPERT_TOP_K)
            ]
        )
        assert np.allclose(
            entry[MLP_ACTIVATION_ROWS_TAP_ID], expected_activation, rtol=0.0, atol=1e-6
        )
    final = capture[FINAL_READOUT_INDEX]
    for key in NEW_TAP_KEYS:
        assert final[key] is None
    assert final[MOE_ROUTING_TAP_ID] is None
    assert len(capture) == FINAL_READOUT_INDEX + 1


def test_runtime_v3_constants():
    assert MODULE_TAP_RUNTIME_SCHEMA_VERSION == "sno.inkling2_module_tap_runtime.v3"
    assert STATE_TAP_IDS == ("visit_entry", "post_attention", "post_mlp")
    assert AGGREGATE_TAP_IDS == (
        "moe_routing",
        "attention_heads",
        "expert_contribution",
        "attention_rows",
        "mlp_neurons",
    )
    assert TAP_IDS == (
        "visit_entry",
        "post_attention",
        "post_mlp",
        "moe_routing",
        "attention_heads",
        "expert_contribution",
        "attention_rows",
        "mlp_neurons",
    )
    assert HEAD_COUNT == 24
    assert KV_HEAD_COUNT == 8
    assert HEAD_DIM == 128
    assert REL_EXTENT == 1024
    assert INTERMEDIATE_SIZE == 1152
    assert EXPERT_TOP_K == 8


def test_session_v3_captures_all_taps_and_is_reversible():
    layers = [_FakeLayer(index) for index in range(24)]
    original_swiglu = sys.modules[__name__]._softcapped_swiglu
    original_call = _FakeLayer.__call__
    original_route = _FakeMLP.route
    original_posts = [
        (layer._post, layer._post_compiled, layer._post_exact) for layer in layers
    ]
    session = InklingModuleTapSessionV3(layers)
    assert session.is_patched is False
    with session:
        assert isinstance(session, InklingModuleTapSessionV2)
        assert session.is_patched is True
        assert sys.modules[__name__]._softcapped_swiglu is not original_swiglu
        assert _FakeLayer.__call__ is not original_call
        assert _FakeMLP.route is not original_route
        for layer in layers:
            assert layer._pre is layer._pre_compiled is layer._pre_exact
            assert layer._post is layer._post_compiled is layer._post_exact
            assert "_pre" in layer.__dict__
            assert "_pre_compiled" in layer.__dict__
            assert "_pre_exact" in layer.__dict__
        capture = session.run_forward(_FakeTextModel(layers), INPUT_IDS)
        assert session.visit_count == FINAL_READOUT_INDEX + 1
        _assert_final_token_values(capture, layers, sorted_rows=True)
    assert session.is_patched is False
    assert sys.modules[__name__]._softcapped_swiglu is original_swiglu
    assert _FakeLayer.__call__ is original_call
    assert _FakeMLP.route is original_route
    for layer, (post, compiled, exact) in zip(layers, original_posts):
        assert layer._post is post
        assert layer._post_compiled is compiled
        assert layer._post_exact is exact
        assert "_pre" not in layer.__dict__
        assert "_pre_compiled" not in layer.__dict__
        assert "_pre_exact" not in layer.__dict__


def test_session_v3_unsorted_rows_mapping():
    layers = [_FakeLayer(index, sorted_rows=False) for index in range(24)]
    session = InklingModuleTapSessionV3(layers)
    with session:
        capture = session.run_forward(_FakeTextModel(layers), INPUT_IDS)
        assert session.visit_count == FINAL_READOUT_INDEX + 1
        _assert_final_token_values(capture, layers, sorted_rows=False)


def test_session_v3_restores_on_exception():
    layers = [_FakeLayer(index) for index in range(24)]
    original_swiglu = sys.modules[__name__]._softcapped_swiglu
    original_call = _FakeLayer.__call__
    session = InklingModuleTapSessionV3(layers)
    with pytest.raises(RuntimeError, match="boom"):
        with session:
            raise RuntimeError("boom")
    assert session.is_patched is False
    assert sys.modules[__name__]._softcapped_swiglu is original_swiglu
    assert _FakeLayer.__call__ is original_call
    for layer in layers:
        assert "_pre" not in layer.__dict__
        assert "_pre_compiled" not in layer.__dict__
        assert "_pre_exact" not in layer.__dict__


def test_session_v3_multiple_swiglu_calls_raise():
    layers = [_FakeLayer(index, multiple_swiglu_calls=True) for index in range(24)]
    session = InklingModuleTapSessionV3(layers)
    with session:
        with pytest.raises(
            ValueError, match="multiple routed-expert MLP activation calls"
        ):
            session.run_forward(_FakeTextModel(layers), INPUT_IDS)


def test_record_mlp_activation_filters_shape_and_requires_active_visit():
    session = InklingModuleTapSessionV3([_FakeLayer(0)])
    session._record_mlp_activation(np.zeros((1, INTERMEDIATE_SIZE), dtype=np.float32))
    assert session._active_activation is None
    with session:
        session._record_mlp_activation(
            np.zeros((1, INTERMEDIATE_SIZE), dtype=np.float32)
        )
        assert session._active_activation is None
        session._record_mlp_activation(np.zeros((1, 7), dtype=np.float32))
        assert session._active_activation is None


def test_session_v3_pre_hook_outside_active_visit_raises():
    layers = [_FakeLayer(index) for index in range(24)]
    with InklingModuleTapSessionV3(layers):
        with pytest.raises(RuntimeError, match="outside an active visit"):
            layers[0]._pre(
                np.ones((1, TOKEN_LENGTH, HIDDEN_SIZE), dtype=np.float32),
                [],
                None,
                None,
            )


@pytest.mark.parametrize(
    "bug, expected_match",
    [
        ("q_heads", "Expected q to have shape"),
        ("rel_extent", "Expected rel to have shape"),
        ("gate_width", "Expected gate to have shape"),
    ],
)
def test_session_v3_rejects_bad_pre_shapes(bug, expected_match):
    layers = [_FakeLayer(index, pre_shape_bug=bug) for index in range(24)]
    with InklingModuleTapSessionV3(layers) as session:
        with pytest.raises(ValueError, match=expected_match):
            session.run_forward(_FakeTextModel(layers), INPUT_IDS)


def test_run_forward_rejects_unexpected_visit_count():
    layers = [_FakeLayer(index) for index in range(24)]
    with InklingModuleTapSessionV3(layers) as session:
        with pytest.raises(ValueError, match="observed 48"):
            session.run_forward(
                _FakeTextModel(layers), INPUT_IDS, expected_visit_count=47
            )


def test_run_forward_rejects_extra_hidden_states():
    layers = [_FakeLayer(index) for index in range(24)]
    with InklingModuleTapSessionV3(layers) as session:
        with pytest.raises(ValueError, match="exactly one final readout"):
            session.run_forward(
                _FakeTextModel(layers, extra_hidden_states=True), INPUT_IDS
            )


def test_repeated_run_forward_resets_sink_and_visit_counter():
    layers = [_FakeLayer(index) for index in range(24)]
    session = InklingModuleTapSessionV3(layers)
    second_ids = np.asarray([[4, 5, 6]], dtype=np.int64)
    with session:
        first = session.run_forward(_FakeTextModel(layers), INPUT_IDS)
        assert len(first) == FINAL_READOUT_INDEX + 1
        assert session.visit_count == FINAL_READOUT_INDEX + 1
        second = session.run_forward(_FakeTextModel(layers), second_ids)
        assert len(second) == FINAL_READOUT_INDEX + 1
        assert session.visit_count == FINAL_READOUT_INDEX + 1
        assert not np.array_equal(
            first[0]["visit_entry"], second[0]["visit_entry"]
        )
        assert not np.array_equal(
            first[0][ATTENTION_PROJECT_TAP_ID]["q"],
            second[0][ATTENTION_PROJECT_TAP_ID]["q"],
        )


def test_session_v3_requires_non_empty_homogeneous_layers():
    with pytest.raises(ValueError):
        InklingModuleTapSessionV3([])
    with pytest.raises(ValueError):
        InklingModuleTapSessionV3(123)

    class _OtherLayer(_FakeLayer):
        pass

    with pytest.raises(ValueError):
        InklingModuleTapSessionV3([_FakeLayer(0), _OtherLayer(1)])


def test_helpers_reject_out_of_range_and_bad_widths():
    with pytest.raises(ValueError, match="route row index out of range"):
        _final_route_outputs(
            np.zeros((8, 1, HIDDEN_SIZE), dtype=np.float32),
            [0, 1, 2, 3, 4, 5, 6, 99],
            EXPERT_TOP_K,
        )
    with pytest.raises(ValueError, match="MLP activation width drifted"):
        _final_activation_rows(
            np.zeros((8, 7), dtype=np.float32),
            [0, 1, 2, 3, 4, 5, 6, 7],
            EXPERT_TOP_K,
        )
    with pytest.raises(ValueError, match="weight tensor shape"):
        _final_route_weights(np.zeros((8,), dtype=np.float32), EXPERT_TOP_K)
    with pytest.raises(ValueError, match="route weight count drifted"):
        _final_route_weights(
            np.zeros((1, 1, EXPERT_TOP_K - 1), dtype=np.float32), EXPERT_TOP_K
        )
    weights = _final_route_weights(
        np.arange(EXPERT_TOP_K, dtype=np.float32).reshape(1, EXPERT_TOP_K),
        EXPERT_TOP_K,
    )
    assert weights == [float(value) for value in range(EXPERT_TOP_K)]


def test_runtime_v3_module_imports_no_mlx_or_omlx():
    code = (
        "import sys; "
        "import neural_geometry.inkling2_module_tap_runtime_v3; "
        "assert 'mlx' not in sys.modules; "
        "assert 'omlx' not in sys.modules"
    )
    environment = dict(os.environ)
    src_path = str(ROOT / "src")
    existing = environment.get("PYTHONPATH")
    environment["PYTHONPATH"] = (
        src_path if not existing else src_path + os.pathsep + existing
    )
    completed = subprocess.run(
        [sys.executable, "-c", code],
        cwd=ROOT,
        env=environment,
        check=False,
        capture_output=True,
        text=True,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout == ""
    assert completed.stderr == ""
