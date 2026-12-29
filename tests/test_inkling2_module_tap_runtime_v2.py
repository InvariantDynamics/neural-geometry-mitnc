from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from neural_geometry import inkling2_observer as observer
from neural_geometry.inkling2_module_tap_runtime_v2 import (
    MODULE_TAP_RUNTIME_SCHEMA_VERSION,
    ROUTING_TAP_ID,
    STATE_TAP_IDS,
    TAP_IDS,
    TAP_POST_ATTENTION,
    TAP_POST_MLP,
    TAP_VISIT_ENTRY,
    InklingModuleTapSessionV2,
)


ROOT = Path(__file__).resolve().parents[1]
HIDDEN_SIZE = 4
FINAL_READOUT_INDEX = 48


class _FakeMLP:
    def __init__(self, layer_index: int = 0) -> None:
        self.layer_index = layer_index
        self.calls = 0

    def route(self, x, x32=None):
        arr = np.asarray(x, dtype=np.float64)
        if arr.ndim == 1:
            arr = arr[None, :]
        row_sum = arr.sum(axis=1)
        base = np.floor(np.abs(row_sum) * 100.0).astype(np.int64)
        offsets = np.arange(8, dtype=np.int64) * 7 + self.layer_index * 3
        indices = (base[:, None] + offsets[None, :]) % 128
        weights = 0.5 + (
            (
                np.abs(row_sum)[:, None] * 10.0
                + np.arange(8, dtype=np.float64)[None, :]
            )
            % 5.0
        ) * 0.25
        return indices.astype(np.int64), weights.astype(np.float64)

    def unreduced(self, x, x32, *, sorted_rows=False):
        if sorted_rows is not True:
            raise AssertionError("FakeMLP.unreduced must be called sorted_rows=True")
        self.calls += 1
        arr = np.asarray(x, dtype=np.float64)
        route_input = arr[:, -1, :] if arr.ndim == 3 else arr
        self.route(route_input, x32)
        return x * 2.0, x32 * 2.0, None


class _FakeLayer:
    def __init__(self, layer_index: int) -> None:
        self.layer_index = layer_index
        self.mlp = _FakeMLP(layer_index)
        self._post = self._post_impl
        self._post_compiled = self._post
        self._post_exact = self._post

    def _post_attn(self, out, gate, h_in, mlp_blocks, s2, messages=None):
        residual = out + h_in * 0.25 + float(self.layer_index)
        x = residual + 1.0
        return residual, x, x, s2

    def _post_mlp(self, residual, z, zw, s3, h_in, rows):
        h_out = residual + z * 0.125 + float(self.layer_index)
        return h_out, s3

    def _post_impl(self, out, gate, h_in, mlp_blocks, s2, s3, messages=None):
        residual, x, x32, s2 = self._post_attn(
            out, gate, h_in, mlp_blocks, s2, messages
        )
        z, zw, rows = self.mlp.unreduced(x, x32, sorted_rows=True)
        h_out, s3 = self._post_mlp(residual, z, zw, s3, h_in, rows)
        return h_out, s2, s3

    def __call__(self, h, blocks, cache=None, bank=None, tau=None):
        out = h * 0.5
        result, _, _ = self._post_compiled(
            out, None, h, blocks, None, None, None
        )
        return result


class _FakeTextModel:
    def __init__(self, layers) -> None:
        self.layers = list(layers)
        self.schedule = observer.build_visit_schedule()

    def __call__(self, input_ids, *, capture_layer_ids, return_hidden):
        if capture_layer_ids != []:
            raise AssertionError("module tap session requests no capture_layer_ids")
        if return_hidden is not True:
            raise AssertionError("module tap session requests return_hidden")
        h = _initial_hidden(input_ids)
        blocks = []
        for layer_index, _pass_index in self.schedule:
            h = self.layers[layer_index](h, blocks)
        return SimpleNamespace(hidden_states=[h * 0.5 + 1.0])


def _initial_hidden(input_ids) -> np.ndarray:
    ids = np.asarray(input_ids, dtype=np.float64)
    batch, length = ids.shape
    values = np.arange(
        batch * length * HIDDEN_SIZE, dtype=np.float64
    ).reshape(batch, length, HIDDEN_SIZE)
    return (values + ids[:, :, None] + 1.0).astype(np.float32)


def _input_ids(seed: int = 0) -> np.ndarray:
    return np.asarray([[seed + 1, seed + 2, seed + 3]], dtype=np.int64)


def _reference_states(
    input_ids, layers
) -> dict[int, dict[str, object]]:
    h = _initial_hidden(input_ids)
    schedule = observer.build_visit_schedule()
    expected: dict[int, dict[str, object]] = {}
    for visit, (layer_index, _pass_index) in enumerate(schedule):
        layer = layers[layer_index]
        visit_entry = h.copy()
        out = h * 0.5
        residual = out + h * 0.25 + float(layer.layer_index)
        x = residual + 1.0
        z = x * 2.0
        h_out = residual + z * 0.125 + float(layer.layer_index)
        reference_mlp = _FakeMLP(layer.layer_index)
        indices, weights = reference_mlp.route(x[:, -1, :], None)
        expected[visit] = {
            TAP_VISIT_ENTRY: visit_entry,
            TAP_POST_ATTENTION: residual,
            TAP_POST_MLP: h_out,
            ROUTING_TAP_ID: {
                "expert_indices": [int(v) for v in indices[-1].tolist()],
                "router_weights": [float(v) for v in weights[-1].tolist()],
            },
        }
        h = h_out
    expected[FINAL_READOUT_INDEX] = {
        TAP_VISIT_ENTRY: h * 0.5 + 1.0,
        TAP_POST_ATTENTION: None,
        TAP_POST_MLP: None,
        ROUTING_TAP_ID: None,
    }
    return expected


def _assert_capture_matches(
    capture: dict[int, dict[str, object]],
    expected: dict[int, dict[str, object]],
) -> None:
    assert set(capture) == set(range(FINAL_READOUT_INDEX + 1))
    for visit in range(FINAL_READOUT_INDEX + 1):
        assert set(capture[visit]) == set(TAP_IDS)
        for tap in STATE_TAP_IDS:
            captured = capture[visit][tap]
            expected_state = expected[visit][tap]
            if expected_state is None:
                assert captured is None
            else:
                assert captured is not None
                np.testing.assert_array_equal(captured, expected_state)
        captured_routing = capture[visit][ROUTING_TAP_ID]
        expected_routing = expected[visit][ROUTING_TAP_ID]
        if expected_routing is None:
            assert captured_routing is None
        else:
            assert isinstance(captured_routing, dict)
            assert captured_routing == expected_routing
            assert len(captured_routing["expert_indices"]) == 8
            assert len(captured_routing["router_weights"]) == 8
            assert all(
                type(value) is int
                for value in captured_routing["expert_indices"]
            )
            assert all(
                type(value) is float
                for value in captured_routing["router_weights"]
            )


def test_runtime_v2_constants() -> None:
    assert TAP_VISIT_ENTRY == "visit_entry"
    assert TAP_POST_ATTENTION == "post_attention"
    assert TAP_POST_MLP == "post_mlp"
    assert ROUTING_TAP_ID == "moe_routing"
    assert STATE_TAP_IDS == ("visit_entry", "post_attention", "post_mlp")
    assert TAP_IDS == (
        "visit_entry",
        "post_attention",
        "post_mlp",
        "moe_routing",
    )
    assert (
        MODULE_TAP_RUNTIME_SCHEMA_VERSION
        == "sno.inkling2_module_tap_runtime.v2"
    )


def test_session_v2_captures_state_and_routing_and_is_reversible() -> None:
    layers = [_FakeLayer(index) for index in range(24)]
    original_class_call = _FakeLayer.__call__
    original_route = _FakeMLP.route
    originals = [
        (layer._post, layer._post_compiled, layer._post_exact)
        for layer in layers
    ]
    input_ids = _input_ids(3)
    expected = _reference_states(
        input_ids, [_FakeLayer(index) for index in range(24)]
    )

    session = InklingModuleTapSessionV2(layers)
    assert session.is_patched is False
    assert session.visit_count == 0

    with session:
        assert session.is_patched is True
        assert _FakeLayer.__call__ is not original_class_call
        assert _FakeMLP.route is not original_route
        for layer, (post, _compiled, exact) in zip(layers, originals):
            assert layer._post is not post
            assert layer._post is layer._post_compiled
            assert layer._post is layer._post_exact
            assert layer._post is not exact

        capture = session.run_forward(_FakeTextModel(layers), input_ids)
        assert session.is_patched is True
        assert session.visit_count == 49
        _assert_capture_matches(capture, expected)
        for visit in (0, 5, 6, 17, 18, 29, 30, 47):
            for tap in STATE_TAP_IDS:
                assert np.array_equal(
                    capture[visit][tap], expected[visit][tap]
                )
            assert capture[visit][ROUTING_TAP_ID] == expected[visit][
                ROUTING_TAP_ID
            ]
        assert capture[48][TAP_VISIT_ENTRY] is not None
        assert capture[48][TAP_POST_ATTENTION] is None
        assert capture[48][TAP_POST_MLP] is None
        assert capture[48][ROUTING_TAP_ID] is None

    assert session.is_patched is False
    assert _FakeLayer.__call__ is original_class_call
    assert _FakeMLP.route is original_route
    for layer, (post, compiled, exact) in zip(layers, originals):
        assert layer._post is post
        assert layer._post_compiled is compiled
        assert layer._post_exact is exact

    plain_layers = [_FakeLayer(index) for index in range(24)]
    plain_result = _FakeTextModel(plain_layers)(
        input_ids, capture_layer_ids=[], return_hidden=True
    )
    assert np.array_equal(
        plain_result.hidden_states[0],
        expected[FINAL_READOUT_INDEX][TAP_VISIT_ENTRY],
    )


def test_session_v2_restores_inherited_moe_route() -> None:
    class BaseMoE:
        def route(self, x, x32=None):
            indices = np.tile(np.arange(8, dtype=np.int64), (1, 1))
            weights = np.ones((1, 8), dtype=np.float64)
            return indices, weights

    class DerivedMoE(BaseMoE):
        pass

    class LayerWithDerivedMoE(_FakeLayer):
        def __init__(self, layer_index: int) -> None:
            super().__init__(layer_index)
            self.mlp = DerivedMoE()

        def __call__(self, h, blocks, cache=None, bank=None, tau=None):
            # The inherited route has no unreduced; simply exercise route.
            self.mlp.route(h[:, -1, :], None)
            return h

    layer = LayerWithDerivedMoE(0)
    original_route = BaseMoE.route
    assert "route" not in DerivedMoE.__dict__

    def single_layer_text_model(input_ids, *, capture_layer_ids, return_hidden):
        assert capture_layer_ids == []
        assert return_hidden is True
        h = _initial_hidden(input_ids)
        out = layer(h, [])
        return SimpleNamespace(hidden_states=[out])

    session = InklingModuleTapSessionV2([layer])
    with session:
        assert "route" in DerivedMoE.__dict__
        assert DerivedMoE.route is not original_route
        result = session.run_forward(
            single_layer_text_model, _input_ids(), expected_visit_count=1
        )
        assert result[0][ROUTING_TAP_ID] is not None
    assert "route" not in DerivedMoE.__dict__
    assert DerivedMoE.route is original_route


def test_repeated_run_forward_resets_sink_and_visit_counter() -> None:
    layers = [_FakeLayer(index) for index in range(24)]
    first_ids = _input_ids(0)
    second_ids = _input_ids(11)
    expected_first = _reference_states(
        first_ids, [_FakeLayer(index) for index in range(24)]
    )
    expected_second = _reference_states(
        second_ids, [_FakeLayer(index) for index in range(24)]
    )
    session = InklingModuleTapSessionV2(layers)
    with session:
        first = session.run_forward(_FakeTextModel(layers), first_ids)
        assert len(first) == 49
        assert session.visit_count == 49
        second = session.run_forward(_FakeTextModel(layers), second_ids)
        assert len(second) == 49
        assert session.visit_count == 49
        assert not np.array_equal(
            first[0][TAP_VISIT_ENTRY], second[0][TAP_VISIT_ENTRY]
        )
        assert first[0][ROUTING_TAP_ID] != second[0][ROUTING_TAP_ID]
        _assert_capture_matches(first, expected_first)
        _assert_capture_matches(second, expected_second)
        repeat = session.run_forward(_FakeTextModel(layers), first_ids)
        _assert_capture_matches(repeat, expected_first)


def test_nested_active_visit_reentry_and_route_outside_visit_raise() -> None:
    layers = [_FakeLayer(index) for index in range(24)]
    session = InklingModuleTapSessionV2(layers)
    with session:
        with pytest.raises(RuntimeError):
            session.__enter__()

        patched_route = _FakeMLP.route
        with pytest.raises(RuntimeError, match="outside an active visit"):
            patched_route(
                layers[0].mlp,
                np.ones((1, HIDDEN_SIZE), dtype=np.float32),
                None,
            )

        original_post_attn = layers[0]._post_attn

        def nested_post_attn(out, gate, h_in, blocks, s2, messages=None):
            layers[1](h_in, blocks)
            return original_post_attn(
                out, gate, h_in, blocks, s2, messages
            )

        layers[0]._post_attn = nested_post_attn
        with pytest.raises(RuntimeError, match="nested"):
            session.run_forward(_FakeTextModel(layers), _input_ids())


def test_session_v2_requires_non_empty_homogeneous_layers() -> None:
    with pytest.raises(ValueError):
        InklingModuleTapSessionV2([])
    with pytest.raises(ValueError):
        InklingModuleTapSessionV2(123)

    class OtherLayer(_FakeLayer):
        pass

    with pytest.raises(ValueError):
        InklingModuleTapSessionV2([_FakeLayer(0), OtherLayer(1)])


def test_run_forward_rejects_unexpected_visit_count() -> None:
    layers = [_FakeLayer(index) for index in range(24)]
    session = InklingModuleTapSessionV2(layers)
    with session:
        with pytest.raises(ValueError, match="observed 48"):
            session.run_forward(
                _FakeTextModel(layers),
                _input_ids(),
                expected_visit_count=47,
            )


def test_run_forward_rejects_extra_hidden_states() -> None:
    layers = [_FakeLayer(index) for index in range(24)]

    def bad_text_model(input_ids, *, capture_layer_ids, return_hidden):
        h = _initial_hidden(input_ids)
        blocks = []
        for layer_index, _pass_index in observer.build_visit_schedule():
            h = layers[layer_index](h, blocks)
        return SimpleNamespace(hidden_states=[h, h])

    session = InklingModuleTapSessionV2(layers)
    with session:
        with pytest.raises(ValueError, match="exactly one final readout"):
            session.run_forward(bad_text_model, _input_ids())


def test_runtime_v2_module_imports_no_mlx_or_omlx() -> None:
    code = (
        "import sys; "
        "import neural_geometry.inkling2_module_tap_runtime_v2; "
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
