"""In-memory, reversible module-level tap overlay for Inkling-2-Mini layers.

The overlay observes three states per layer visit without modifying any oMLX
patch file:

- ``visit_entry``: the partial block sum ``h`` entering the layer visit,
- ``post_attention``: the post-attention residual state returned by
  ``Inkling2Layer._post_attn``,
- ``post_mlp``: the layer output returned by ``Inkling2Layer._post_mlp``,
  which is also the next partial block sum.

``InklingModuleTapSession`` monkeypatches the layer class ``__call__`` and the
instance ``_post`` / ``_post_compiled`` / ``_post_exact`` attributes in memory
only, and restores them exactly on exit. It never imports ``mlx`` or ``omlx``
at import time.
"""

from __future__ import annotations

from typing import Any, Sequence


TAP_VISIT_ENTRY = "visit_entry"
TAP_POST_ATTENTION = "post_attention"
TAP_POST_MLP = "post_mlp"
TAP_IDS = (TAP_VISIT_ENTRY, TAP_POST_ATTENTION, TAP_POST_MLP)
FINAL_READOUT_INDEX = 48
MODULE_TAP_RUNTIME_SCHEMA_VERSION = "sno.inkling2_module_tap_runtime.v1"

_POST_ATTRIBUTE_NAMES = ("_post", "_post_compiled", "_post_exact")


class InklingModuleTapSession:
    """Reversible in-memory tap overlay over a sequence of Inkling2 layers."""

    def __init__(self, layers: Sequence[Any]) -> None:
        if isinstance(layers, (str, bytes)) or not isinstance(layers, Sequence):
            raise ValueError(
                "Inkling2 module tap session requires a sequence of layers"
            )
        layer_list = list(layers)
        if not layer_list:
            raise ValueError(
                "Inkling2 module tap session requires at least one layer"
            )
        layer_class = type(layer_list[0])
        if any(type(layer) is not layer_class for layer in layer_list):
            raise ValueError(
                "Inkling2 module tap session requires layers of one class"
            )
        self.layers: list[Any] = layer_list
        self._sink: dict[int, dict[str, Any]] = {}
        self._next_visit = 0
        self._active_visit: int | None = None
        self._original_class_call: Any = None
        self._layer_originals: dict[int, dict[str, tuple[bool, Any]]] = {}
        self._class_call_in_dict = False
        self._layer_class: type | None = None
        self._patched = False

    @property
    def visit_count(self) -> int:
        if not self._sink:
            return 0
        return max(self._sink) + 1

    @property
    def is_patched(self) -> bool:
        return bool(self._patched)

    def _make_tap_post(self, layer: Any):
        session = self

        def tap_post(out, gate, h_in, mlp_blocks, s2, s3, messages=None):
            residual, x, x32, s2 = layer._post_attn(
                out, gate, h_in, mlp_blocks, s2, messages
            )
            visit = session._active_visit
            if visit is None:
                raise RuntimeError(
                    "Inkling2 module tap post hook ran outside an active visit"
                )
            sink_entry = session._sink[visit]
            sink_entry[TAP_POST_ATTENTION] = residual
            z, zw, rows = layer.mlp.unreduced(x, x32, sorted_rows=True)
            h_out, s3 = layer._post_mlp(residual, z, zw, s3, h_in, rows)
            sink_entry[TAP_POST_MLP] = h_out
            return h_out, s2, s3

        return tap_post

    def __enter__(self) -> "InklingModuleTapSession":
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
        if self._layer_class is not None:
            if self._class_call_in_dict:
                self._layer_class.__call__ = self._original_class_call
            elif "__call__" in self._layer_class.__dict__:
                delattr(self._layer_class, "__call__")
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
        }
        return dict(self._sink)
