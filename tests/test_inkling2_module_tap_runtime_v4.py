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
from neural_geometry.inkling2_module_tap_runtime_v3 import InklingModuleTapSessionV3
from neural_geometry.inkling2_module_tap_runtime_v4 import (
    ATTENTION_PROBE_STATES_TAP_ID,
    ATTENTION_ROW_PROBE_STRATA,
    MODULE_TAP_RUNTIME_SCHEMA_VERSION,
    POSITION_BIN_COUNT,
    POSITION_STRATUM_COUNT,
    POSITION_STRATUM_NAMES,
    InklingModuleTapSessionV4,
    attention_probe_positions,
    position_strata_for_length,
)


ROOT = Path(__file__).resolve().parents[1]
TOKEN_LENGTH = 64
HIDDEN_SIZE = 4
INPUT_IDS = np.arange(1, TOKEN_LENGTH + 1, dtype=np.int64).reshape(1, TOKEN_LENGTH)


def _softcapped_swiglu(gate, up, gcap, ucap, scale=None):
    gate_array = np.asarray(gate, dtype=np.float32)
    up_array = np.asarray(up, dtype=np.float32)
    if scale is not None:
        factor = np.asarray(scale, dtype=np.float32)
        gate_array = gate_array * factor
        up_array = up_array * factor
    return (gate_array + 0.5 * up_array).astype(np.float32)


def _route_indices(layer_index: int, token_index: int) -> np.ndarray:
    return (
        (layer_index * 3 + token_index * 7 + np.arange(8) * 5) % 128
    ).astype(np.int64)


def _route_weights(layer_index: int, token_index: int) -> np.ndarray:
    return (
        1.0 + 0.01 * (np.arange(8) + token_index) + 0.001 * layer_index
    ).astype(np.float64)


def _gate_row(layer_index: int, token_index: int, route_index: int) -> np.ndarray:
    return (
        np.linspace(0.1, 0.2, 1152, dtype=np.float32)
        + 0.0001 * ((token_index + route_index + layer_index) % 13)
    ).astype(np.float32)


def _up_row(layer_index: int, token_index: int, route_index: int) -> np.ndarray:
    return (
        np.linspace(0.3, 0.4, 1152, dtype=np.float32)
        + 0.0002 * ((token_index + 2 * route_index + layer_index) % 11)
    ).astype(np.float32)


class _FakeMLP:
    def __init__(self, layer_index: int, *, sorted_rows: bool = True) -> None:
        self.layer_index = layer_index
        self.sorted_rows = sorted_rows

    def route(self, x, x32=None):
        array = np.asarray(x, dtype=np.float32)
        if array.ndim == 1:
            array = array[None, :]
        flat = array.reshape(-1, array.shape[-1])
        token_count = flat.shape[0]
        indices = np.stack(
            [_route_indices(self.layer_index, t) for t in range(token_count)]
        )
        weights = np.stack(
            [_route_weights(self.layer_index, t) for t in range(token_count)]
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
        flat_route_count = token_count * 8
        if self.sorted_rows:
            indices = np.stack(
                [_route_indices(self.layer_index, t) for t in range(token_count)]
            ).reshape(-1)
            order = np.argsort(indices, kind="stable")
            inverse = np.argsort(order, kind="stable")
            sorted_order = order
        else:
            inverse = None
            sorted_order = np.arange(flat_route_count, dtype=np.int64)
        gate_rows = np.stack(
            [
                _gate_row(self.layer_index, int(r) // 8, int(r) % 8)
                for r in sorted_order
            ]
        )
        up_rows = np.stack(
            [
                _up_row(self.layer_index, int(r) // 8, int(r) % 8)
                for r in sorted_order
            ]
        )
        activation = _softcapped_swiglu(gate_rows, up_rows, 4.0, 25.0, None)
        weights = np.stack(
            [_route_weights(self.layer_index, t) for t in range(token_count)]
        ).reshape(1, token_count, 8)
        z = np.ones((flat_route_count, 1, 4), dtype=np.float32)
        return z, weights, inverse


class _FakeLayer:
    def __init__(self, layer_index: int, *, sorted_rows: bool = True) -> None:
        self.layer_index = layer_index
        self.mlp = _FakeMLP(layer_index, sorted_rows=sorted_rows)
        self._post = self._post_impl
        self._post_compiled = self._post
        self._post_exact = self._post

    def _pre(self, h, blocks, ks, vs, tau=None, messages=None):
        batch, length, _ = h.shape
        q = np.full(
            (batch, 24, length, 128), 0.01 * (self.layer_index + 1), dtype=np.float32
        )
        k = np.full((batch, 8, length, 128), 0.02, dtype=np.float32)
        v = np.full((batch, 8, length, 128), 0.03, dtype=np.float32)
        rel = np.zeros((batch, length, 24, 1024), dtype=np.float32)
        gate = np.zeros((batch, length, 24 * 128), dtype=np.float32)
        sink = np.full((batch, length, 24), -0.5, dtype=np.float32)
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
        out = np.full(
            (h.shape[0], 24, h.shape[1], 128), 0.5, dtype=np.float32
        )
        result, _, _ = self._post_compiled(
            out, gate, h, blocks, None, None, None
        )
        return result


class _FakeTextModel:
    def __init__(self, layers) -> None:
        self.layers = list(layers)
        self.schedule = observer.build_visit_schedule()

    def __call__(self, input_ids, *, capture_layer_ids, return_hidden):
        if capture_layer_ids != []:
            raise AssertionError("runtime v4 requests no capture_layer_ids")
        if return_hidden is not True:
            raise AssertionError("runtime v4 requests return_hidden")
        h = np.ones((1, TOKEN_LENGTH, HIDDEN_SIZE), dtype=np.float32)
        h = h + 0.01 * np.asarray(input_ids, dtype=np.float32)[:, :, None]
        blocks: list = []
        for layer_index, _pass_index in self.schedule:
            h = self.layers[layer_index](h, blocks)
        return SimpleNamespace(hidden_states=[h * 0.5])


def test_runtime_v4_constants_and_strata():
    assert MODULE_TAP_RUNTIME_SCHEMA_VERSION == "sno.inkling2_module_tap_runtime.v4"
    assert POSITION_BIN_COUNT == 8
    assert POSITION_STRATUM_COUNT == 11
    assert len(POSITION_STRATUM_NAMES) == 11
    assert ATTENTION_ROW_PROBE_STRATA == (
        "early_label_prefix",
        "window_boundary",
        "final_token",
    )
    strata = position_strata_for_length(1382)
    assert list(strata) == list(POSITION_STRATUM_NAMES)
    covered = sorted(index for name in POSITION_STRATUM_NAMES[:8] for index in strata[name])
    assert covered == list(range(1382))
    assert strata["early_label_prefix"] == list(range(32))
    assert strata["window_boundary"] == [357, 358, 359]
    assert strata["final_token"] == [1381]
    assert attention_probe_positions(1382) == {
        "early_label_prefix": 31,
        "window_boundary": 358,
        "final_token": 1381,
    }
    strata_1381 = position_strata_for_length(1381)
    assert strata_1381["window_boundary"] == [356, 357, 358]
    strata_1383 = position_strata_for_length(1383)
    assert strata_1383["window_boundary"] == [358, 359, 360]


def test_session_v4_captures_position_strata_and_restores():
    layers = [_FakeLayer(index) for index in range(24)]
    original_swiglu = sys.modules[__name__]._softcapped_swiglu
    original_call = _FakeLayer.__call__
    original_route = _FakeMLP.route
    observed: list[tuple[int, tuple[str, ...]]] = []
    session = InklingModuleTapSessionV4(
        layers,
        visit_observer=lambda visit, entry: observed.append((visit, tuple(entry))),
    )
    with session:
        assert isinstance(session, InklingModuleTapSessionV3)
        assert isinstance(session, InklingModuleTapSessionV2)
        assert sys.modules[__name__]._softcapped_swiglu is not original_swiglu
        assert _FakeLayer.__call__ is not original_call
        assert _FakeMLP.route is not original_route
        capture = session.run_forward(_FakeTextModel(layers), INPUT_IDS)
        assert session.visit_count == 49
        assert len(observed) == 48
        assert [visit for visit, _ in observed] == list(range(48))
        for visit in range(48):
            entry = capture[visit]
            strata = entry["position_strata"]
            assert set(strata) == set(POSITION_STRATUM_NAMES)
            expected_indices = _route_indices(layers[0].layer_index, 0)  # shape only
            for name in POSITION_STRATUM_NAMES:
                stratum = strata[name]
                assert stratum["position_count"] > 0
                assert len(stratum["head_contribution_shares"]) == 24
                assert sum(stratum["head_contribution_shares"]) == pytest.approx(1.0)
                assert len(stratum["head_gated_output_norm_means"]) == 24
                assert len(stratum["selection_counts"]) == 128
                assert sum(stratum["selection_counts"]) == 8 * stratum["position_count"]
                assert stratum["attention_probe"] == (
                    name in ATTENTION_ROW_PROBE_STRATA
                )
                assert stratum["output_norm_mean"] == pytest.approx(
                    np.sqrt(128.0) * 0.5, rel=1e-4
                )
                assert stratum["gated_output_norm_mean"] == pytest.approx(
                    np.sqrt(128.0) * 0.25, rel=1e-4
                )
                assert stratum["gate_sigmoid_mean"] == pytest.approx(0.5, rel=1e-6)
                assert stratum["sink_logit_mean"] == pytest.approx(-0.5, rel=1e-6)
                assert all(
                    share == pytest.approx(1.0 / 24.0, rel=1e-5)
                    for share in stratum["head_contribution_shares"]
                )
                assert 8 <= stratum["unique_expert_count"] <= 128
                if name == "final_token":
                    assert stratum["unique_expert_count"] == 8
                assert len(stratum["top_neurons"]) == 16
                assert stratum["top_neurons"][0]["activation_max"] >= (
                    stratum["top_neurons"][-1]["activation_max"]
                )
            probes = entry[ATTENTION_PROBE_STATES_TAP_ID]
            assert set(probes) == set(ATTENTION_ROW_PROBE_STRATA)
            for probe_name, probe in probes.items():
                assert probe["q"].shape == (24, 128)
                assert probe["rel"].shape == (24, 1024)
                assert probe["sink"].shape == (24,)
                assert probe["out"].shape == (24, 128)
        assert capture[48]["position_strata"] is None
        assert capture[48][ATTENTION_PROBE_STATES_TAP_ID] is None
    assert session.is_patched is False
    assert sys.modules[__name__]._softcapped_swiglu is original_swiglu
    assert _FakeLayer.__call__ is original_call
    assert _FakeMLP.route is original_route
    for layer in layers:
        assert "_pre" not in layer.__dict__
        assert "_pre_compiled" not in layer.__dict__
        assert "_pre_exact" not in layer.__dict__


def test_session_v4_unsorted_rows_mapping():
    layers = [_FakeLayer(index, sorted_rows=False) for index in range(24)]
    session = InklingModuleTapSessionV4(layers)
    schedule = observer.build_visit_schedule()
    with session:
        capture = session.run_forward(_FakeTextModel(layers), INPUT_IDS)
        for visit in range(48):
            strata = capture[visit]["position_strata"]
            final = strata["final_token"]
            layer_index = schedule[visit][0]
            expected = set(
                int(value) for value in _route_indices(layer_index, TOKEN_LENGTH - 1)
            )
            selected = {
                index for index, count in enumerate(final["selection_counts"]) if count > 0
            }
            assert selected == expected
            assert final["position_count"] == 1
            assert sum(final["selection_counts"]) == 8


def test_session_v4_restores_on_exception():
    layers = [_FakeLayer(index) for index in range(24)]
    original_swiglu = sys.modules[__name__]._softcapped_swiglu
    original_call = _FakeLayer.__call__
    session = InklingModuleTapSessionV4(layers)
    with pytest.raises(RuntimeError, match="boom"):
        with session:
            raise RuntimeError("boom")
    assert session.is_patched is False
    assert sys.modules[__name__]._softcapped_swiglu is original_swiglu
    assert _FakeLayer.__call__ is original_call
    assert all("_pre" not in layer.__dict__ for layer in layers)


def test_session_v4_rejects_bad_pre_shapes():
    class BadLayer(_FakeLayer):
        def _pre(self, h, blocks, ks, vs, tau=None, messages=None):
            result = super()._pre(h, blocks, ks, vs, tau, messages)
            q = result[0][:, :23]
            return (q, *result[1:])

    layers = [BadLayer(index) for index in range(24)]
    with InklingModuleTapSessionV4(layers) as session:
        with pytest.raises(ValueError, match="Expected q to have shape"):
            session.run_forward(_FakeTextModel(layers), INPUT_IDS)


def test_session_v4_requires_non_empty_homogeneous_layers():
    with pytest.raises(ValueError):
        InklingModuleTapSessionV4([])
    with pytest.raises(ValueError):
        InklingModuleTapSessionV4(123)


def test_runtime_v4_module_imports_no_mlx_or_omlx():
    code = (
        "import sys; "
        "import neural_geometry.inkling2_module_tap_runtime_v4; "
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
