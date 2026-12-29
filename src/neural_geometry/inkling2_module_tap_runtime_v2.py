"""In-memory, reversible module-level and MoE-routing tap overlay (v2).

The v2 overlay observes four states per layer visit without modifying any oMLX
patch file:

- ``visit_entry``: the partial block sum ``h`` entering the layer visit,
- ``post_attention``: the post-attention residual state returned by
  ``Inkling2Layer._post_attn``,
- ``post_mlp``: the layer output returned by ``Inkling2Layer._post_mlp``,
  which is also the next partial block sum,
- ``moe_routing``: the final-token top-k expert selection and router weights
  recorded from ``Inkling2MoE.route``.

``InklingModuleTapSessionV2`` monkeypatches the layer class ``__call__``, the
instance ``_post`` / ``_post_compiled`` / ``_post_exact`` attributes, and the
MoE class ``route`` method in memory only, and restores them exactly on exit.
It never imports ``mlx`` or ``omlx`` at import time.
"""

from __future__ import annotations

from typing import Any, Sequence

from neural_geometry.inkling2_module_tap_runtime import (
    FINAL_READOUT_INDEX,
    InklingModuleTapSession,
    TAP_POST_ATTENTION,
    TAP_POST_MLP,
    TAP_VISIT_ENTRY,
)


TAP_VISIT_ENTRY = TAP_VISIT_ENTRY
TAP_POST_ATTENTION = TAP_POST_ATTENTION
TAP_POST_MLP = TAP_POST_MLP
ROUTING_TAP_ID = "moe_routing"
STATE_TAP_IDS = (TAP_VISIT_ENTRY, TAP_POST_ATTENTION, TAP_POST_MLP)
TAP_IDS = (*STATE_TAP_IDS, ROUTING_TAP_ID)
MODULE_TAP_RUNTIME_SCHEMA_VERSION = "sno.inkling2_module_tap_runtime.v2"

_POST_ATTRIBUTE_NAMES = ("_post", "_post_compiled", "_post_exact")


def _as_python_list(value: Any) -> list[Any]:
    if hasattr(value, "tolist"):
        result = value.tolist()
        if isinstance(result, list):
            return result
        return [result]
    return list(value)


class InklingModuleTapSessionV2(InklingModuleTapSession):
    """Reversible in-memory tap overlay with MoE routing capture."""

    def __init__(self, layers: Sequence[Any]) -> None:
        super().__init__(layers)
        first_mlp = getattr(self.layers[0], "mlp", None)
        self._moe_class: type | None = type(first_mlp) if first_mlp is not None else None
        self._original_moe_route: Any = None
        self._moe_route_in_dict = False

    def __enter__(self) -> "InklingModuleTapSessionV2":
        if self._patched:
            raise RuntimeError("Inkling2 module tap session is already active")
        session = self
        layer_class = type(self.layers[0])
        self._layer_class = layer_class
        self._class_call_in_dict = "__call__" in layer_class.__dict__
        self._original_class_call = layer_class.__call__

        def patched_call(layer, h, blocks, cache=None, bank=None, tau=None):
            if session._active_visit is not None:
                raise RuntimeError(
                    "nested Inkling2 module tap visit is not supported"
                )
            visit = session._next_visit
            session._next_visit += 1
            session._active_visit = visit
            session._sink[visit] = {
                TAP_VISIT_ENTRY: h,
                TAP_POST_ATTENTION: None,
                TAP_POST_MLP: None,
                ROUTING_TAP_ID: None,
            }
            try:
                out = session._original_class_call(
                    layer, h, blocks, cache=cache, bank=bank, tau=tau
                )
            finally:
                session._active_visit = None
            session._sink[visit][TAP_POST_MLP] = out
            return out

        layer_class.__call__ = patched_call

        if self._moe_class is not None:
            self._moe_route_in_dict = "route" in self._moe_class.__dict__
            self._original_moe_route = self._moe_class.route

            def patched_route(moe, x, x32=None):
                result = session._original_moe_route(moe, x, x32)
                inds, weights = result
                visit = session._active_visit
                if visit is None:
                    raise RuntimeError(
                        "Inkling2 module tap MoE route hook ran outside an "
                        "active visit"
                    )
                last_inds = _as_python_list(inds[-1])
                last_weights = _as_python_list(weights[-1])
                session._sink[visit][ROUTING_TAP_ID] = {
                    "expert_indices": [int(value) for value in last_inds],
                    "router_weights": [float(value) for value in last_weights],
                }
                return inds, weights

            self._moe_class.route = patched_route

        for index, layer in enumerate(self.layers):
            originals: dict[str, tuple[bool, Any]] = {}
            for name in _POST_ATTRIBUTE_NAMES:
                if name in layer.__dict__:
                    originals[name] = (True, layer.__dict__[name])
                else:
                    originals[name] = (False, None)
            self._layer_originals[index] = originals
            tap_post = self._make_tap_post(layer)
            for name in _POST_ATTRIBUTE_NAMES:
                setattr(layer, name, tap_post)

        self._patched = True
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        if not self._patched:
            return False
        if self._layer_class is not None:
            if self._class_call_in_dict:
                self._layer_class.__call__ = self._original_class_call
            elif "__call__" in self._layer_class.__dict__:
                delattr(self._layer_class, "__call__")
        if self._moe_class is not None:
            if self._moe_route_in_dict:
                self._moe_class.route = self._original_moe_route
            elif "route" in self._moe_class.__dict__:
                delattr(self._moe_class, "route")
        for index, layer in enumerate(self.layers):
            originals = self._layer_originals.get(index, {})
            for name in _POST_ATTRIBUTE_NAMES:
                present, value = originals.get(name, (False, None))
                if present:
                    setattr(layer, name, value)
                elif name in layer.__dict__:
                    delattr(layer, name)
        self._layer_originals = {}
        self._layer_class = None
        self._moe_class = None
        self._original_moe_route = None
        self._moe_route_in_dict = False
        self._patched = False
        self._active_visit = None
        return False

    def run_forward(
        self,
        text_model_call: Any,
        input_ids: Any,
        *,
        expected_visit_count: int = 48,
    ) -> dict[int, dict[str, Any]]:
        self._sink = {}
        self._next_visit = 0
        self._active_visit = None
        result = text_model_call(
            input_ids, capture_layer_ids=[], return_hidden=True
        )
        if self._next_visit != expected_visit_count:
            raise ValueError(
                "Inkling2 module tap visit count drifted: expected "
                f"{expected_visit_count}, observed {self._next_visit}"
            )
        hidden_states = getattr(result, "hidden_states", None)
        if not isinstance(hidden_states, (list, tuple)) or len(hidden_states) != 1:
            raise ValueError(
                "Inkling2 module tap forward must return exactly one final "
                "readout hidden state"
            )
        self._sink[FINAL_READOUT_INDEX] = {
            TAP_VISIT_ENTRY: hidden_states[-1],
            TAP_POST_ATTENTION: None,
            TAP_POST_MLP: None,
            ROUTING_TAP_ID: None,
        }
        return dict(self._sink)
