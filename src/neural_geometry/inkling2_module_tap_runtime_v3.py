"""Inkling2 module tap runtime v3.

This version adds support for capturing:
- Attention project inputs (q, k, v, rel, gate)
- Attention output (out, gate)
- MLP activation rows and expert route outputs/weights

The tap captures:
- ATTENTION_PROJECT_TAP_ID: q, k, v, rel, gate, sink
- ATTENTION_OUTPUT_TAP_ID: out, gate
- MLP_ACTIVATION_ROWS_TAP_ID: activation rows from routed expert
- EXPERT_ROUTE_OUTPUTS_TAP_ID: expert outputs from routing
- EXPERT_ROUTE_WEIGHTS_TAP_ID: expert weights from routing

"""

from __future__ import annotations

import sys
from typing import Any, Sequence

from neural_geometry.inkling2_module_tap_runtime import FINAL_READOUT_INDEX, TAP_POST_ATTENTION, TAP_POST_MLP, TAP_VISIT_ENTRY
from neural_geometry.inkling2_module_tap_runtime_v2 import InklingModuleTapSessionV2, ROUTING_TAP_ID

MOE_ROUTING_TAP_ID = "moe_routing"
ATTENTION_PROJECT_TAP_ID = "attention_pre"
ATTENTION_OUTPUT_TAP_ID = "attention_output"
EXPERT_ROUTE_OUTPUTS_TAP_ID = "expert_route_outputs"
EXPERT_ROUTE_WEIGHTS_TAP_ID = "expert_route_weights"
MLP_ACTIVATION_ROWS_TAP_ID = "mlp_activation_rows"

STATE_TAP_IDS = (TAP_VISIT_ENTRY, TAP_POST_ATTENTION, TAP_POST_MLP)
AGGREGATE_TAP_IDS = ("moe_routing", "attention_heads", "expert_contribution", "attention_rows", "mlp_neurons")
TAP_IDS = (*STATE_TAP_IDS, *AGGREGATE_TAP_IDS)
MODULE_TAP_RUNTIME_SCHEMA_VERSION = "sno.inkling2_module_tap_runtime.v3"

INTERMEDIATE_SIZE = 1152
EXPERT_TOP_K = 8
HEAD_COUNT = 24
KV_HEAD_COUNT = 8
HEAD_DIM = 128
REL_EXTENT = 1024

_PRE_ATTRIBUTE_NAMES = ("_pre", "_pre_compiled", "_pre_exact")


def _flatten_python_list(value):
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        result = []
        for item in value:
            result.extend(_flatten_python_list(item))
        return result
    return [value]


def _final_route_outputs(z, rows, top_k):
    hidden = int(z.shape[-1])
    if rows is not None:
        rows_flat = _flatten_python_list(rows)
        rows_last = [int(item) for item in rows_flat[-top_k:]]
        if len(rows_last) != top_k:
            raise ValueError("Inkling2 module tap runtime v3 route rows are too short")
        z_flat = z.reshape(-1, hidden)
        for index in rows_last:
            if index < 0 or index >= int(z_flat.shape[0]):
                raise ValueError("Inkling2 module tap runtime v3 route row index out of range")
        return z_flat[rows_last]
    return z.reshape(-1, top_k, hidden)[-1]


def _final_activation_rows(activation, rows, top_k):
    last = int(activation.shape[-1])
    if last != INTERMEDIATE_SIZE:
        raise ValueError("Inkling2 module tap runtime v3 MLP activation width drifted")
    if rows is not None:
        rows_flat = _flatten_python_list(rows)
        rows_last = [int(item) for item in rows_flat[-top_k:]]
        if len(rows_last) != top_k:
            raise ValueError("Inkling2 module tap runtime v3 route rows are too short")
        activation_flat = activation.reshape(-1, last)
        for index in rows_last:
            if index < 0 or index >= int(activation_flat.shape[0]):
                raise ValueError("Inkling2 module tap runtime v3 route row index out of range")
        return activation_flat[rows_last]
    return activation.reshape(-1, top_k, last)[-1]


def _final_route_weights(zw, top_k):
    if len(zw.shape) == 3:
        last = zw[0, -1]
    elif len(zw.shape) == 2:
        last = zw[-1]
    else:
        raise ValueError("Inkling2 module tap runtime v3 weight tensor shape is unsupported")
    values = [float(item) for item in _flatten_python_list(last)]
    if len(values) != top_k:
        raise ValueError("Inkling2 module tap runtime v3 route weight count drifted")
    return values


class InklingModuleTapSessionV3(InklingModuleTapSessionV2):
    def __init__(self, layers: Sequence[Any]) -> None:
        super().__init__(layers)
        self._swiglu_module: Any = None
        self._original_swiglu: Any = None
        self._pre_originals: dict[int, dict[str, tuple[bool, Any]]] = {}
        self._active_activation: Any = None

    def __enter__(self):
        if self._patched:
            raise RuntimeError("Inkling2 module tap session is already active")
        super().__enter__()

        layer_module = sys.modules[type(self.layers[0]).__module__]
        if not hasattr(layer_module, "_softcapped_swiglu"):
            raise ValueError(
                "Inkling2 module tap runtime v3 requires the layer module to define _softcapped_swiglu"
            )
        original_swiglu = getattr(layer_module, "_softcapped_swiglu")
        self._swiglu_module = layer_module
        self._original_swiglu = original_swiglu

        def patched_swiglu(gate, up, gcap, ucap, scale=None):
            result = original_swiglu(gate, up, gcap, ucap, scale)
            self._record_mlp_activation(result)
            return result

        layer_module._softcapped_swiglu = patched_swiglu

        for index in range(len(self.layers)):
            layer = self.layers[index]
            self._pre_originals[index] = {}
            original_pre = layer._pre
            tap_pre = self._make_tap_pre(layer, original_pre)
            for name in _PRE_ATTRIBUTE_NAMES:
                if name in layer.__dict__:
                    self._pre_originals[index][name] = (True, getattr(layer, name))
                else:
                    self._pre_originals[index][name] = (False, None)
            layer._pre = tap_pre
            layer._pre_compiled = tap_pre
            layer._pre_exact = tap_pre

        return self

    def __exit__(self, exc_type, exc, tb):
        if not self._patched:
            return False
        if self._swiglu_module is not None:
            self._swiglu_module._softcapped_swiglu = self._original_swiglu
        for index in range(len(self.layers)):
            layer = self.layers[index]
            for name in _PRE_ATTRIBUTE_NAMES:
                present, value = self._pre_originals.get(index, {}).get(name, (False, None))
                if present:
                    setattr(layer, name, value)
                elif hasattr(layer, name):
                    delattr(layer, name)
        self._pre_originals = {}
        self._swiglu_module = None
        self._original_swiglu = None
        self._active_activation = None
        return super().__exit__(exc_type, exc, tb)

    def _make_tap_pre(self, layer, original_pre):
        def tap_pre(h, blocks, ks, vs, tau=None, messages=None):
            result = original_pre(h, blocks, ks, vs, tau, messages)
            if not isinstance(result, tuple) or len(result) != 9:
                raise ValueError("Inkling2 module tap pre hook expected a 9-tuple")
            q, k, v, rel, gate, sink, ks_out, vs_out, h_n = result
            visit = self._active_visit
            if visit is None:
                raise RuntimeError("Inkling2 module tap pre hook ran outside an active visit")
            if q.ndim != 4 or q.shape[1] != HEAD_COUNT or q.shape[3] != HEAD_DIM:
                raise ValueError(
                    f"Expected q to have shape (batch, seq, head, dim) with head_dim=128, got {q.shape}"
                )
            if k.ndim != 4 or k.shape[1] != KV_HEAD_COUNT or k.shape[3] != HEAD_DIM:
                raise ValueError(
                    f"Expected k to have shape (batch, seq, head, dim) with head_dim=128, got {k.shape}"
                )
            if v.ndim != 4 or v.shape[1] != KV_HEAD_COUNT or v.shape[3] != HEAD_DIM:
                raise ValueError(
                    f"Expected v to have shape (batch, seq, head, dim) with head_dim=128, got {v.shape}"
                )
            if rel.ndim != 4 or rel.shape[2] != HEAD_COUNT or rel.shape[3] != REL_EXTENT:
                raise ValueError(
                    f"Expected rel to have shape (batch, seq, head, rel_extent) with rel_extent=1024, got {rel.shape}"
                )
            if gate.ndim != 3 or gate.shape[2] != HEAD_COUNT * HEAD_DIM:
                raise ValueError(
                    f"Expected gate to have shape (batch, seq, head_dim), got {gate.shape}"
                )
            if sink.ndim != 3 or sink.shape[2] != HEAD_COUNT:
                raise ValueError(
                    f"Expected sink to have shape (batch, seq, head), got {sink.shape}"
                )
            self._sink[visit][ATTENTION_PROJECT_TAP_ID] = {
                "q": q[0, :, -1, :],
                "k": k[0, :, :, :],
                "v": v[0, :, :, :],
                "rel": rel[0, -1, :, :],
                "gate": gate[0, -1, :],
                "sink": sink[0, -1, :]
            }
            return result

        return tap_pre

    def _make_tap_post(self, layer):
        def tap_post(out, gate, h_in, mlp_blocks, s2, s3, messages=None):
            visit = self._active_visit
            if visit is None:
                raise RuntimeError("Inkling2 module tap post hook ran outside an active visit")
            sink_entry = self._sink[visit]
            if out.ndim != 4 or out.shape[1] != HEAD_COUNT or out.shape[3] != HEAD_DIM:
                raise ValueError(
                    f"Expected out to have shape (batch, seq, head, dim) with head_dim=128, got {out.shape}"
                )
            if gate.ndim != 3 or gate.shape[2] != HEAD_COUNT * HEAD_DIM:
                raise ValueError(
                    f"Expected gate to have shape (batch, seq, head_dim), got {gate.shape}"
                )
            sink_entry[ATTENTION_OUTPUT_TAP_ID] = {
                "out": out[0, :, -1, :],
                "gate": gate[0, -1, :]
            }
            residual, x, x32, s2 = layer._post_attn(out, gate, h_in, mlp_blocks, s2, messages)
            sink_entry[TAP_POST_ATTENTION] = residual
            self._active_activation = None
            z, zw, rows = layer.mlp.unreduced(x, x32, sorted_rows=True)
            route = sink_entry.get(MOE_ROUTING_TAP_ID)
            if (
                not isinstance(route, dict)
                or not isinstance(route.get("expert_indices"), list)
                or len(route["expert_indices"]) != EXPERT_TOP_K
            ):
                raise ValueError("Inkling2 module tap runtime v3 requires the final-token MoE routing observation")
            sink_entry[EXPERT_ROUTE_OUTPUTS_TAP_ID] = _final_route_outputs(z, rows, EXPERT_TOP_K)
            sink_entry[EXPERT_ROUTE_WEIGHTS_TAP_ID] = _final_route_weights(zw, EXPERT_TOP_K)
            activation = self._active_activation
            if activation is None:
                raise ValueError("Inkling2 module tap runtime v3 did not capture the routed-expert MLP activation")
            sink_entry[MLP_ACTIVATION_ROWS_TAP_ID] = _final_activation_rows(activation, rows, EXPERT_TOP_K)
            self._active_activation = None
            h_out, s3 = layer._post_mlp(residual, z, zw, s3, h_in, rows)
            sink_entry[TAP_POST_MLP] = h_out
            return (h_out, s2, s3)

        return tap_post

    def _record_mlp_activation(self, activation):
        if activation is None or getattr(activation, "ndim", 0) < 1:
            return
        if self._active_visit is None:
            return
        if int(activation.shape[-1]) != INTERMEDIATE_SIZE:
            return
        if self._active_activation is not None:
            raise ValueError("Inkling2 module tap runtime v3 observed multiple routed-expert MLP activation calls within one visit")
        self._active_activation = activation

    def run_forward(self, text_model_call, input_ids, *, expected_visit_count=48):
        result = super().run_forward(text_model_call, input_ids, expected_visit_count=expected_visit_count)
        for visit in range(0, FINAL_READOUT_INDEX):
            visit_data = result[visit]
            for tap_id in (ATTENTION_PROJECT_TAP_ID, ATTENTION_OUTPUT_TAP_ID, EXPERT_ROUTE_OUTPUTS_TAP_ID, EXPERT_ROUTE_WEIGHTS_TAP_ID, MLP_ACTIVATION_ROWS_TAP_ID):
                if tap_id not in visit_data:
                    raise ValueError(f"Inkling2 module tap runtime v3 missing tap {tap_id} at visit {visit}")
        final_entry = result[FINAL_READOUT_INDEX]
        for tap_id in (
            ATTENTION_PROJECT_TAP_ID,
            ATTENTION_OUTPUT_TAP_ID,
            EXPERT_ROUTE_OUTPUTS_TAP_ID,
            EXPERT_ROUTE_WEIGHTS_TAP_ID,
            MLP_ACTIVATION_ROWS_TAP_ID,
        ):
            if tap_id not in final_entry:
                final_entry[tap_id] = None
        return result
