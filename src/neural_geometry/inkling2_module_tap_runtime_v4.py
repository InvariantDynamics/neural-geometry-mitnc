"""In-memory, reversible position-stratified tap overlay (v4).

Extends the v3 overlay with bounded per-position reductions over 11 position
strata per visit:

- ``bin_0`` .. ``bin_7``: 8 contiguous equal-width position bins;
- ``early_label_prefix``: positions ``0 .. min(31, L - 1)``;
- ``window_boundary``: positions ``{L - 1025, L - 1024, L - 1023}`` clamped;
- ``final_token``: position ``L - 1``.

The v3 final-token taps remain unchanged. The overlay also retains small
per-position slices for the three attention-row probe strata so the capture
module can run its reference equivalence check. Raw per-position tensors are
never retained in the session sink. It never imports ``mlx`` or ``omlx`` at
import time.
"""

from __future__ import annotations

import sys
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from neural_geometry.inkling2_module_tap_runtime import (
    FINAL_READOUT_INDEX,
    TAP_POST_ATTENTION,
    TAP_POST_MLP,
    TAP_VISIT_ENTRY,
)
from neural_geometry.inkling2_module_tap_runtime_v3 import (
    ATTENTION_OUTPUT_TAP_ID,
    ATTENTION_PROJECT_TAP_ID,
    EXPERT_ROUTE_OUTPUTS_TAP_ID,
    EXPERT_ROUTE_WEIGHTS_TAP_ID,
    EXPERT_TOP_K,
    HEAD_COUNT,
    HEAD_DIM,
    INTERMEDIATE_SIZE,
    KV_HEAD_COUNT,
    MLP_ACTIVATION_ROWS_TAP_ID,
    MOE_ROUTING_TAP_ID,
    REL_EXTENT,
    InklingModuleTapSessionV3,
    _final_activation_rows as _v3_final_activation_rows,
    _final_route_outputs as _v3_final_route_outputs,
    _final_route_weights as _v3_final_route_weights,
)


POSITION_BIN_COUNT = 8
EARLY_LABEL_PREFIX_TOKENS = 32
WINDOW_BOUNDARY_OFFSETS = (-1, 0, 1)
POSITION_STRATUM_NAMES = (
    "bin_0",
    "bin_1",
    "bin_2",
    "bin_3",
    "bin_4",
    "bin_5",
    "bin_6",
    "bin_7",
    "early_label_prefix",
    "window_boundary",
    "final_token",
)
POSITION_STRATUM_COUNT = len(POSITION_STRATUM_NAMES)
ATTENTION_ROW_PROBE_STRATA = (
    "early_label_prefix",
    "window_boundary",
    "final_token",
)
ATTENTION_PROBE_STATES_TAP_ID = "attention_probe_states"
MODULE_TAP_RUNTIME_SCHEMA_VERSION = "sno.inkling2_module_tap_runtime.v4"
TOP_K_LIST_LIMIT = 5
GLOBAL_TOP_NEURON_LIMIT = 16
SLIDING_WINDOW_SIZE = 1024


def position_strata_for_length(length: int) -> dict[str, list[int]]:
    """Return the 11 position strata for a prompt of ``length`` tokens."""
    if not isinstance(length, int) or isinstance(length, bool) or length < 1:
        raise ValueError("prompt length must be a positive integer")
    strata: dict[str, list[int]] = {
        f"bin_{index}": [] for index in range(POSITION_BIN_COUNT)
    }
    for index in range(length):
        bin_index = min(
            POSITION_BIN_COUNT - 1,
            (index * POSITION_BIN_COUNT) // length,
        )
        strata[f"bin_{bin_index}"].append(index)
    strata["early_label_prefix"] = list(
        range(0, min(EARLY_LABEL_PREFIX_TOKENS, length))
    )
    boundary_center = length - SLIDING_WINDOW_SIZE
    strata["window_boundary"] = sorted(
        {
            max(0, min(length - 1, boundary_center + offset))
            for offset in WINDOW_BOUNDARY_OFFSETS
        }
    )
    strata["final_token"] = [length - 1]
    return strata


def attention_probe_positions(length: int) -> dict[str, int]:
    """Return the probe position for each attention-row probe stratum."""
    if not isinstance(length, int) or isinstance(length, bool) or length < 1:
        raise ValueError("prompt length must be a positive integer")
    return {
        "early_label_prefix": min(EARLY_LABEL_PREFIX_TOKENS - 1, length - 1),
        "window_boundary": max(0, min(length - 1, length - SLIDING_WINDOW_SIZE)),
        "final_token": length - 1,
    }


def _as_float32_numpy(value: Any, state_converter: Callable[[Any], Any] | None) -> np.ndarray:
    if value is None:
        raise ValueError("Inkling2 module tap runtime v4 is missing a tensor")
    if isinstance(value, np.ndarray):
        return np.asarray(value, dtype=np.float32)
    converted = state_converter(value) if state_converter is not None else value
    try:
        return np.asarray(converted, dtype=np.float32)
    except Exception:
        import mlx.core as mx  # lazy fallback for MLX dtypes NumPy cannot read

        return np.asarray(converted.astype(mx.float32), dtype=np.float32)


def _softmax_rows(values: np.ndarray) -> np.ndarray:
    array = np.asarray(values, dtype=np.float64)
    array = array - np.max(array, axis=1, keepdims=True)
    exponents = np.exp(array)
    return exponents / np.sum(exponents, axis=1, keepdims=True)


class InklingModuleTapSessionV4(InklingModuleTapSessionV3):
    """Reversible in-memory tap overlay with position-stratified reductions."""

    def __init__(
        self,
        layers: Sequence[Any],
        *,
        state_converter: Callable[[Any], Any] | None = None,
        visit_observer: Callable[[int, Mapping[str, Any]], None] | None = None,
    ) -> None:
        super().__init__(layers)
        self._state_converter = state_converter
        self._visit_observer = visit_observer
        self._active_pre_tensors: dict[str, Any] | None = None
        self._active_route_all: tuple[Any, Any] | None = None
        self._v3_patched_route: Any = None

    def set_visit_observer(
        self, observer: Callable[[int, Mapping[str, Any]], None] | None
    ) -> None:
        self._visit_observer = observer

    def __enter__(self) -> "InklingModuleTapSessionV4":
        if self._patched:
            raise RuntimeError("Inkling2 module tap session is already active")
        super().__enter__()
        session = self
        if self._moe_class is not None:
            self._v3_patched_route = self._moe_class.route

            def patched_route_v4(moe, x, x32=None):
                inds, weights = session._v3_patched_route(moe, x, x32)
                if session._active_visit is None:
                    raise RuntimeError(
                        "Inkling2 module tap runtime v4 MoE route hook ran outside "
                        "an active visit"
                    )
                session._active_route_all = (inds, weights)
                return inds, weights

            self._moe_class.route = patched_route_v4
        for layer in self.layers:
            previous_pre = layer._pre

            def tap_pre_v4(
                h, blocks, ks, vs, tau=None, messages=None, _previous_pre=previous_pre
            ):
                result = _previous_pre(h, blocks, ks, vs, tau, messages)
                if not isinstance(result, tuple) or len(result) != 9:
                    raise ValueError(
                        "Inkling2 module tap pre hook expected a 9-tuple"
                    )
                session._active_pre_tensors = {
                    "q": result[0],
                    "k": result[1],
                    "v": result[2],
                    "rel": result[3],
                    "gate": result[4],
                    "sink": result[5],
                }
                return result

            layer._pre = tap_pre_v4
            layer._pre_compiled = tap_pre_v4
            layer._pre_exact = tap_pre_v4
        self._active_pre_tensors = None
        self._active_route_all = None
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if not self._patched:
            return False
        if self._moe_class is not None and self._v3_patched_route is not None:
            self._moe_class.route = self._v3_patched_route
        self._v3_patched_route = None
        self._active_pre_tensors = None
        self._active_route_all = None
        return super().__exit__(exc_type, exc, tb)

    def _make_tap_post(self, layer: Any):
        session = self

        def tap_post(out, gate, h_in, mlp_blocks, s2, s3, messages=None):
            visit = session._active_visit
            if visit is None:
                raise RuntimeError(
                    "Inkling2 module tap post hook ran outside an active visit"
                )
            sink_entry = session._sink[visit]
            if out.ndim != 4 or out.shape[1] != HEAD_COUNT or out.shape[3] != HEAD_DIM:
                raise ValueError(
                    "Expected out to have shape (batch, seq, head, dim) with "
                    f"head_dim={HEAD_DIM}, got {out.shape}"
                )
            if gate.ndim != 3 or gate.shape[2] != HEAD_COUNT * HEAD_DIM:
                raise ValueError(
                    "Expected gate to have shape (batch, seq, head_dim), got "
                    f"{gate.shape}"
                )
            sink_entry[ATTENTION_OUTPUT_TAP_ID] = {
                "out": out[0, :, -1, :],
                "gate": gate[0, -1, :],
            }
            pre_tensors = session._active_pre_tensors
            if pre_tensors is None:
                raise ValueError(
                    "Inkling2 module tap runtime v4 did not capture pre-attention tensors"
                )
            residual, x, x32, s2 = layer._post_attn(
                out, gate, h_in, mlp_blocks, s2, messages
            )
            sink_entry[TAP_POST_ATTENTION] = residual
            session._active_activation = None
            z, zw, rows = layer.mlp.unreduced(x, x32, sorted_rows=True)
            route = sink_entry.get(MOE_ROUTING_TAP_ID)
            if (
                not isinstance(route, dict)
                or not isinstance(route.get("expert_indices"), list)
                or len(route["expert_indices"]) != EXPERT_TOP_K
            ):
                raise ValueError(
                    "Inkling2 module tap runtime v4 requires the final-token MoE routing observation"
                )
            sink_entry[EXPERT_ROUTE_OUTPUTS_TAP_ID] = _v3_final_route_outputs(
                z, rows, EXPERT_TOP_K
            )
            sink_entry[EXPERT_ROUTE_WEIGHTS_TAP_ID] = _v3_final_route_weights(
                zw, EXPERT_TOP_K
            )
            activation = session._active_activation
            if activation is None:
                raise ValueError(
                    "Inkling2 module tap runtime v4 did not capture the routed-expert MLP activation"
                )
            sink_entry[MLP_ACTIVATION_ROWS_TAP_ID] = _v3_final_activation_rows(
                activation, rows, EXPERT_TOP_K
            )
            strata, probe_states = session._compute_position_strata(
                out=out,
                gate=gate,
                pre_tensors=pre_tensors,
                activation=activation,
                rows=rows,
                zw=zw,
            )
            sink_entry["position_strata"] = strata
            sink_entry[ATTENTION_PROBE_STATES_TAP_ID] = probe_states
            session._active_pre_tensors = None
            session._active_route_all = None
            session._active_activation = None
            h_out, s3 = layer._post_mlp(residual, z, zw, s3, h_in, rows)
            sink_entry[TAP_POST_MLP] = h_out
            if session._visit_observer is not None:
                session._visit_observer(visit, sink_entry)
            return (h_out, s2, s3)

        return tap_post

    # -- position-stratified reductions ---------------------------------
    def _compute_position_strata(
        self,
        *,
        out: Any,
        gate: Any,
        pre_tensors: Mapping[str, Any],
        activation: Any,
        rows: Any,
        zw: Any,
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        q_full = _as_float32_numpy(pre_tensors["q"], self._state_converter)
        k_full = _as_float32_numpy(pre_tensors["k"], self._state_converter)
        v_full = _as_float32_numpy(pre_tensors["v"], self._state_converter)
        sink_full = _as_float32_numpy(pre_tensors["sink"], self._state_converter)
        out_full = _as_float32_numpy(out, self._state_converter)
        gate_full = _as_float32_numpy(gate, self._state_converter)
        if (
            q_full.ndim != 4
            or k_full.ndim != 4
            or v_full.ndim != 4
            or sink_full.ndim != 3
            or out_full.ndim != 4
            or gate_full.ndim != 3
        ):
            raise ValueError(
                "Inkling2 module tap runtime v4 tensors have unexpected ranks"
            )
        length = int(k_full.shape[2])
        q_np = q_full[0]
        k_np = k_full[0]
        v_np = v_full[0]
        sink_np = sink_full[0]
        out_np = out_full[0]
        gate_np = gate_full[0]

        gate_sigmoid = (
            1.0
            / (
                1.0
                + np.exp(
                    -gate_np.reshape(length, HEAD_COUNT, HEAD_DIM).astype(np.float64)
                )
            )
        ).astype(np.float32)
        out_pos = out_np.transpose(1, 0, 2)
        gated_pos = out_pos * gate_sigmoid
        out_norms = np.linalg.norm(out_pos, axis=2)
        gated_norms = np.linalg.norm(gated_pos, axis=2)
        gate_means = gate_sigmoid.mean(axis=2)
        q_norms = np.linalg.norm(q_np, axis=2)
        k_norms = np.linalg.norm(k_np, axis=2)
        v_norms = np.linalg.norm(v_np, axis=2)

        if self._active_route_all is None:
            raise ValueError(
                "Inkling2 module tap runtime v4 did not capture all-token MoE routing"
            )
        route_indices_raw, route_weights_raw = self._active_route_all
        route_indices = np.asarray(route_indices_raw, dtype=np.int64)
        route_weights = np.asarray(route_weights_raw, dtype=np.float32)
        if route_indices.ndim == 3:
            route_indices = route_indices[0]
            route_weights = route_weights[0]
        if route_indices.shape[0] != length:
            raise ValueError(
                "Inkling2 module tap runtime v4 route rows do not match prompt length"
            )
        zw_np = np.asarray(zw, dtype=np.float32)
        if zw_np.ndim == 3:
            zw_np = zw_np[0]
        if zw_np.shape[0] != length or zw_np.shape[1] != EXPERT_TOP_K:
            raise ValueError(
                "Inkling2 module tap runtime v4 effective weights shape drifted"
            )

        activation_np = _as_float32_numpy(activation, self._state_converter)
        if activation_np.ndim < 2 or activation_np.shape[-1] != INTERMEDIATE_SIZE:
            raise ValueError(
                "Inkling2 module tap runtime v4 MLP activation width drifted"
            )
        activation_flat = activation_np.reshape(-1, INTERMEDIATE_SIZE)
        if rows is not None:
            inverse_rows = np.asarray(
                [int(item) for item in _flatten(rows)], dtype=np.int64
            )
            if inverse_rows.size != route_indices.shape[0] * EXPERT_TOP_K:
                raise ValueError(
                    "Inkling2 module tap runtime v4 route rows length drifted"
                )
            route_rows_by_token = inverse_rows.reshape(length, EXPERT_TOP_K)
        else:
            route_rows_by_token = None

        strata_positions = position_strata_for_length(length)
        strata: dict[str, Any] = {}
        for name in POSITION_STRATUM_NAMES:
            positions = np.asarray(strata_positions[name], dtype=np.int64)
            strata[name] = self._reduce_one_stratum(
                name=name,
                positions=positions,
                length=length,
                out_norms=out_norms,
                gated_norms=gated_norms,
                gate_means=gate_means,
                sink_np=sink_np,
                q_norms=q_norms,
                k_norms=k_norms,
                v_norms=v_norms,
                route_indices=route_indices,
                route_weights=route_weights,
                zw_np=zw_np,
                activation_flat=activation_flat,
                route_rows_by_token=route_rows_by_token,
            )

        rel_np = _as_float32_numpy(pre_tensors["rel"], self._state_converter)[0]
        probe_positions = attention_probe_positions(length)
        probe_states: dict[str, Any] = {}
        for name, position in probe_positions.items():
            probe_states[name] = {
                "position": int(position),
                "q": q_np[:, position, :],
                "rel": rel_np[position, :, :],
                "sink": sink_np[position, :],
                "out": out_np[:, position, :],
            }
        return strata, probe_states

    def _reduce_one_stratum(
        self,
        *,
        name: str,
        positions: np.ndarray,
        length: int,
        out_norms: np.ndarray,
        gated_norms: np.ndarray,
        gate_means: np.ndarray,
        sink_np: np.ndarray,
        q_norms: np.ndarray,
        k_norms: np.ndarray,
        v_norms: np.ndarray,
        route_indices: np.ndarray,
        route_weights: np.ndarray,
        zw_np: np.ndarray,
        activation_flat: np.ndarray,
        route_rows_by_token: np.ndarray | None,
    ) -> dict[str, Any]:
        position_count = int(positions.size)
        if position_count == 0:
            return {
                "position_count": 0,
                "attention_probe": name in ATTENTION_ROW_PROBE_STRATA,
                "output_norm_mean": 0.0,
                "output_norm_max": 0.0,
                "gated_output_norm_mean": 0.0,
                "gated_output_norm_max": 0.0,
                "gate_sigmoid_mean": 0.0,
                "gate_sigmoid_max": 0.0,
                "sink_logit_mean": 0.0,
                "sink_logit_max": 0.0,
                "q_norm_mean": 0.0,
                "q_norm_max": 0.0,
                "k_norm_mean": 0.0,
                "k_norm_max": 0.0,
                "v_norm_mean": 0.0,
                "v_norm_max": 0.0,
                "head_output_norm_means": [0.0] * HEAD_COUNT,
                "head_gated_output_norm_means": [0.0] * HEAD_COUNT,
                "head_gate_sigmoid_means": [0.0] * HEAD_COUNT,
                "head_sink_logit_means": [0.0] * HEAD_COUNT,
                "head_contribution_shares": [0.0] * HEAD_COUNT,
                "max_contribution_share_mean": 0.0,
                "min_contribution_share_mean": 0.0,
                "selection_counts": [0] * 128,
                "router_weight_sums": [0.0] * 128,
                "effective_weight_sums": [0.0] * 128,
                "unique_expert_count": 0,
                "max_selection_share": 0.0,
                "active_neuron_count_mean": 0.0,
                "active_neuron_count_max": 0.0,
                "activation_entropy_nats_mean": 0.0,
                "activation_entropy_nats_max": 0.0,
                "top_neurons": [],
            }

        p_out_norms = np.asarray(out_norms[positions], dtype=np.float64)
        p_gated_norms = np.asarray(gated_norms[positions], dtype=np.float64)
        p_gate_means = np.asarray(gate_means[positions], dtype=np.float64)
        p_sink = np.asarray(sink_np[positions], dtype=np.float64)

        head_output = p_out_norms.mean(axis=0)
        head_gated = p_gated_norms.mean(axis=0)
        head_gate = p_gate_means.mean(axis=0)
        head_sink = p_sink.mean(axis=0)
        total_gated = float(head_gated.sum())
        if not total_gated > 0.0:
            raise ValueError(
                f"Inkling2 module tap runtime v4 stratum {name} gated output norms sum to zero"
            )
        head_shares = head_gated / total_gated

        # experts
        selected = route_indices[positions]
        selected_weights = route_weights[positions]
        selected_effective = zw_np[positions]
        flat_experts = selected.reshape(-1)
        counts = np.bincount(flat_experts, minlength=128).astype(np.int64)
        router_sums = np.bincount(
            flat_experts,
            weights=selected_weights.reshape(-1).astype(np.float64),
            minlength=128,
        )
        effective_sums = np.bincount(
            flat_experts,
            weights=selected_effective.reshape(-1).astype(np.float64),
            minlength=128,
        )
        unique_expert_count = int((counts > 0).sum())
        max_selection_share = float(counts.max() / float(position_count))

        # MLP activations
        if route_rows_by_token is not None:
            act_rows = activation_flat[
                route_rows_by_token[positions].reshape(-1)
            ].reshape(position_count, EXPERT_TOP_K, INTERMEDIATE_SIZE)
        else:
            act_rows = activation_flat.reshape(
                length, EXPERT_TOP_K, INTERMEDIATE_SIZE
            )[positions]
        positive_mask = act_rows > 0.0
        positive = np.where(positive_mask, act_rows, 0.0)
        active_per_position = positive_mask.sum(axis=(1, 2))
        totals = positive.sum(axis=(1, 2))
        log_positive = np.zeros_like(positive)
        np.log(positive, out=log_positive, where=positive_mask)
        sum_positive_log = (positive * log_positive).sum(axis=(1, 2))
        safe_totals = np.where(totals > 0.0, totals, 1.0)
        entropies = -(sum_positive_log - totals * np.log(safe_totals))
        entropies = np.asarray(
            np.where(totals > 0.0, entropies, 0.0), dtype=np.float64
        )

        top_neurons = _stratum_top_neurons(
            act_rows=act_rows, selected_experts=selected
        )

        return {
            "position_count": position_count,
            "attention_probe": name in ATTENTION_ROW_PROBE_STRATA,
            "output_norm_mean": float(p_out_norms.mean()),
            "output_norm_max": float(p_out_norms.max()),
            "gated_output_norm_mean": float(p_gated_norms.mean()),
            "gated_output_norm_max": float(p_gated_norms.max()),
            "gate_sigmoid_mean": float(p_gate_means.mean()),
            "gate_sigmoid_max": float(p_gate_means.max()),
            "sink_logit_mean": float(p_sink.mean()),
            "sink_logit_max": float(p_sink.max()),
            "q_norm_mean": float(
                np.asarray(q_norms[:, positions], dtype=np.float64).mean()
            ),
            "q_norm_max": float(
                np.asarray(q_norms[:, positions], dtype=np.float64).max()
            ),
            "k_norm_mean": float(
                np.asarray(k_norms[:, positions], dtype=np.float64).mean()
            ),
            "k_norm_max": float(
                np.asarray(k_norms[:, positions], dtype=np.float64).max()
            ),
            "v_norm_mean": float(
                np.asarray(v_norms[:, positions], dtype=np.float64).mean()
            ),
            "v_norm_max": float(
                np.asarray(v_norms[:, positions], dtype=np.float64).max()
            ),
            "head_output_norm_means": [float(value) for value in head_output],
            "head_gated_output_norm_means": [float(value) for value in head_gated],
            "head_gate_sigmoid_means": [float(value) for value in head_gate],
            "head_sink_logit_means": [float(value) for value in head_sink],
            "head_contribution_shares": [float(value) for value in head_shares],
            "max_contribution_share_mean": float(head_shares.max()),
            "min_contribution_share_mean": float(head_shares.min()),
            "selection_counts": [int(value) for value in counts],
            "router_weight_sums": [float(value) for value in router_sums],
            "effective_weight_sums": [float(value) for value in effective_sums],
            "unique_expert_count": unique_expert_count,
            "max_selection_share": max_selection_share,
            "active_neuron_count_mean": float(active_per_position.mean()),
            "active_neuron_count_max": int(active_per_position.max()),
            "activation_entropy_nats_mean": float(entropies.mean()),
            "activation_entropy_nats_max": float(entropies.max()),
            "top_neurons": top_neurons,
        }

    def run_forward(
        self,
        text_model_call: Any,
        input_ids: Any,
        *,
        expected_visit_count: int = 48,
    ) -> dict[int, dict[str, Any]]:
        result = super().run_forward(
            text_model_call,
            input_ids,
            expected_visit_count=expected_visit_count,
        )
        for visit in range(0, FINAL_READOUT_INDEX):
            entry = result[visit]
            if "position_strata" not in entry:
                raise ValueError(
                    f"Inkling2 module tap runtime v4 missing position_strata at visit {visit}"
                )
            if ATTENTION_PROBE_STATES_TAP_ID not in entry:
                raise ValueError(
                    f"Inkling2 module tap runtime v4 missing attention_probe_states at visit {visit}"
                )
        final = result[FINAL_READOUT_INDEX]
        final.setdefault("position_strata", None)
        final.setdefault(ATTENTION_PROBE_STATES_TAP_ID, None)
        return result


def _flatten(value: Any) -> list[Any]:
    if hasattr(value, "tolist"):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        result: list[Any] = []
        for item in value:
            result.extend(_flatten(item))
        return result
    return [value]


def _stratum_top_neurons(
    *,
    act_rows: np.ndarray,
    selected_experts: np.ndarray,
) -> list[dict[str, Any]]:
    position_count, top_k, intermediate = act_rows.shape
    total_rows = position_count * top_k
    if total_rows == 0:
        return []
    flat_act = act_rows.reshape(total_rows, intermediate)
    flat_experts = selected_experts.reshape(-1)
    order = np.argsort(flat_experts, kind="stable")
    sorted_experts = flat_experts[order]
    unique_experts, starts = np.unique(sorted_experts, return_index=True)
    ends = np.append(starts[1:], total_rows)

    candidates: list[tuple[float, int, int]] = []
    row_indices_by_expert: dict[int, np.ndarray] = {}
    for expert, start, end in zip(
        unique_experts.tolist(), starts.tolist(), ends.tolist()
    ):
        row_indices = order[start:end]
        row_indices_by_expert[expert] = row_indices
        maxima = flat_act[row_indices].max(axis=0)
        positive_indices = np.flatnonzero(maxima > 0.0)
        if positive_indices.size == 0:
            continue
        limit = min(GLOBAL_TOP_NEURON_LIMIT, int(positive_indices.size))
        if positive_indices.size > limit:
            threshold = float(np.partition(maxima, maxima.size - limit)[-limit])
            pool = np.flatnonzero(maxima >= threshold)
        else:
            pool = positive_indices
        ordered = sorted(
            (int(index) for index in pool),
            key=lambda neuron_index: (-float(maxima[neuron_index]), neuron_index),
        )[:limit]
        for neuron_index in ordered:
            candidates.append(
                (float(maxima[neuron_index]), expert, neuron_index)
            )
    candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
    top: list[dict[str, Any]] = []
    for activation_max, expert, neuron_index in candidates[
        :GLOBAL_TOP_NEURON_LIMIT
    ]:
        row_indices = row_indices_by_expert[expert]
        column = flat_act[row_indices, neuron_index]
        top.append(
            {
                "expert_index": expert,
                "neuron_index": neuron_index,
                "positive_occurrence_count": int((column > 0.0).sum()),
                "activation_mean": float(column.mean()),
                "activation_max": activation_max,
            }
        )
    return top
