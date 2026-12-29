from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from neural_geometry import inkling2_observer as observer
from neural_geometry.inkling2_module_tap_runtime import (
    FINAL_READOUT_INDEX,
    MODULE_TAP_RUNTIME_SCHEMA_VERSION,
    TAP_IDS,
    TAP_POST_ATTENTION,
    TAP_POST_MLP,
    TAP_VISIT_ENTRY,
    InklingModuleTapSession,
)


HIDDEN_SIZE = 4


class _FakeMLP:
    def __init__(self) -> None:
        self.calls = 0

    def unreduced(self, x, x32, *, sorted_rows=False):
        if sorted_rows is not True:
            raise AssertionError("FakeMLP.unreduced must be called sorted_rows=True")
        self.calls += 1
        return x * 2.0, x32 * 2.0, None


class _FakeLayer:
    def __init__(self, layer_index: int) -> None:
        self.layer_index = layer_index
        self.mlp = _FakeMLP()
        self._post = self._post_impl
        self._post_compiled = self._post
        self._post_exact = self._post

    def _post_attn(self, out, gate, h_in, mlp_blocks, s2, messages=None):
        residual = out + h_in * 0.25 + float(self.layer_index)
        x = residual + 1.0
        x32 = x
        return residual, x, x32, s2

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
    values = np.arange(batch * length * HIDDEN_SIZE, dtype=np.float64).reshape(
        batch, length, HIDDEN_SIZE
    )
    return (values + ids[:, :, None] + 1.0).astype(np.float32)


def _input_ids(seed: int = 0) -> np.ndarray:
    return np.asarray([[seed + 1, seed + 2, seed + 3]], dtype=np.int64)


def _reference_states(input_ids, layers) -> dict[int, dict[str, np.ndarray | None]]:
    h = _initial_hidden(input_ids)
    schedule = observer.build_visit_schedule()
    expected: dict[int, dict[str, np.ndarray | None]] = {}
    for visit, (layer_index, _pass_index) in enumerate(schedule):
        layer = layers[layer_index]
        visit_entry = h.copy()
        out = h * 0.5
        residual = out + h * 0.25 + float(layer.layer_index)
        x = residual + 1.0
        z, _zw, rows = layer.mlp.unreduced(x, x, sorted_rows=True)
        h_out, _s3 = layer._post_mlp(residual, z, None, None, h, rows)
        expected[visit] = {
            TAP_VISIT_ENTRY: visit_entry,
            TAP_POST_ATTENTION: residual,
            TAP_POST_MLP: h_out,
        }
        h = h_out
    expected[FINAL_READOUT_INDEX] = {
        TAP_VISIT_ENTRY: h * 0.5 + 1.0,
        TAP_POST_ATTENTION: None,
        TAP_POST_MLP: None,
    }
    return expected


def _assert_capture_matches(
    capture: dict[int, dict[str, object]],
    expected: dict[int, dict[str, object]],
) -> None:
    assert set(capture) == set(range(FINAL_READOUT_INDEX + 1))
    for visit in range(FINAL_READOUT_INDEX + 1):
        for tap in TAP_IDS:
            captured = capture[visit][tap]
            expected_state = expected[visit][tap]
            if expected_state is None:
                assert captured is None
            else:
                assert captured is not None
                np.testing.assert_array_equal(captured, expected_state)


def test_runtime_constants() -> None:
    assert TAP_IDS == ("visit_entry", "post_attention", "post_mlp")
    assert FINAL_READOUT_INDEX == 48
    assert (
        MODULE_TAP_RUNTIME_SCHEMA_VERSION
        == "sno.inkling2_module_tap_runtime.v1"
    )


def test_session_captures_all_taps_and_is_fully_reversible() -> None:
    layers = [_FakeLayer(index) for index in range(24)]
    original_class_call = _FakeLayer.__call__
    originals = [
        (layer._post, layer._post_compiled, layer._post_exact)
        for layer in layers
    ]
    input_ids = _input_ids(3)
    expected = _reference_states(
        input_ids, [_FakeLayer(index) for index in range(24)]
    )

    session = InklingModuleTapSession(layers)
    assert session.is_patched is False
    assert session.visit_count == 0

    with session:
        assert session.is_patched is True
        assert _FakeLayer.__call__ is not original_class_call
        for layer, (post, _compiled, exact) in zip(layers, originals):
            assert layer._post is not post
            assert layer._post is layer._post_compiled
            assert layer._post is layer._post_exact
            assert layer._post is not exact

        capture = session.run_forward(_FakeTextModel(layers), input_ids)
        assert session.is_patched is True
        assert session.visit_count == 49
        _assert_capture_matches(capture, expected)
        # Explicit spot checks on prelude, loop passes, and coda visits.
        for visit in (0, 5, 6, 17, 18, 29, 30, 47):
            for tap in TAP_IDS:
                assert np.array_equal(
                    capture[visit][tap], expected[visit][tap]
                )
        assert np.array_equal(
            capture[48][TAP_VISIT_ENTRY],
            expected[48][TAP_VISIT_ENTRY],
        )
        assert capture[48][TAP_POST_ATTENTION] is None
        assert capture[48][TAP_POST_MLP] is None

    assert session.is_patched is False
    assert _FakeLayer.__call__ is original_class_call
    for layer, (post, compiled, exact) in zip(layers, originals):
        assert layer._post is post
        assert layer._post_compiled is compiled
        assert layer._post_exact is exact

    # The unpatched class behaves exactly as before.
    plain_layers = [_FakeLayer(index) for index in range(24)]
    plain_result = _FakeTextModel(plain_layers)(input_ids, capture_layer_ids=[], return_hidden=True)
    assert np.array_equal(
        plain_result.hidden_states[0], expected[48][TAP_VISIT_ENTRY]
    )


def test_session_restores_attributes_absent_from_instance_dict() -> None:
    layer = _FakeLayer(0)
    del layer._post
    del layer._post_exact
    assert "_post" not in layer.__dict__
    assert "_post_exact" not in layer.__dict__

    session = InklingModuleTapSession([layer])
    with session:
        assert "_post" in layer.__dict__
        assert "_post_compiled" in layer.__dict__
        assert "_post_exact" in layer.__dict__

    assert "_post" not in layer.__dict__
    assert "_post_exact" not in layer.__dict__
    assert "_post_compiled" in layer.__dict__


def test_session_restores_inherited_class_call() -> None:
    class Base:
        def __call__(self, h, blocks, cache=None, bank=None, tau=None):
            return h

    class Derived(Base):
        pass

    layer = Derived()
    original_call = Base.__call__
    session = InklingModuleTapSession([layer])
    with session:
        assert "__call__" in Derived.__dict__
        output = layer(np.ones((1, 2, 3), dtype=np.float32), [])
    assert "__call__" not in Derived.__dict__
    assert Derived.__call__ is original_call
    assert output.shape == (1, 2, 3)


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
    session = InklingModuleTapSession(layers)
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
        _assert_capture_matches(first, expected_first)
        _assert_capture_matches(second, expected_second)


def test_nested_active_visit_and_reentry_raise() -> None:
    layers = [_FakeLayer(index) for index in range(24)]
    session = InklingModuleTapSession(layers)
    with session:
        with pytest.raises(RuntimeError):
            session.__enter__()

        original_post_attn = layers[0]._post_attn

        def nested_post_attn(out, gate, h_in, blocks, s2, messages=None):
            layers[1](h_in, blocks)
            return original_post_attn(
                out, gate, h_in, blocks, s2, messages
            )

        layers[0]._post_attn = nested_post_attn
        with pytest.raises(RuntimeError, match="nested"):
            session.run_forward(_FakeTextModel(layers), _input_ids())


def test_session_requires_non_empty_homogeneous_layers() -> None:
    with pytest.raises(ValueError):
        InklingModuleTapSession([])
    with pytest.raises(ValueError):
        InklingModuleTapSession(123)

    class OtherLayer(_FakeLayer):
        pass

    with pytest.raises(ValueError):
        InklingModuleTapSession([_FakeLayer(0), OtherLayer(1)])


def test_run_forward_rejects_unexpected_visit_count() -> None:
    layers = [_FakeLayer(index) for index in range(24)]
    session = InklingModuleTapSession(layers)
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

    session = InklingModuleTapSession(layers)
    with session:
        with pytest.raises(ValueError, match="exactly one final readout"):
            session.run_forward(bad_text_model, _input_ids())
