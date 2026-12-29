"""Payload-free Neural Atlas Folio-and-Spine Cartography input exporter.

Adapts a validated metadata-only Inkling-2-Mini Model Atlas v2, v3, or v4 read
model (`sno.neural_atlas_inkling2_model_atlas.v2`,
`sno.neural_atlas_inkling2_model_atlas.v3`, or
`sno.neural_atlas_inkling2_model_atlas.v4`)—or a deterministic synthetic 3-tap
looped-transformer specimen—into `orion.neural_folio_cartography_input.v1` JSON
outside the Git repository for `orion-cartography-suite`.

Never imports `mlx` or `omlx`, never loads model weights, never opens a live
model session, never modifies frozen contracts, and never writes runtime files
inside the Git repository.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from neural_geometry.artifact_io import (
    assert_path_outside_repo,
    canonical_json_sha256,
    load_json_object,
    write_json_object,
)
from neural_geometry.cli_validation import emit_validation_result

FOLIO_INPUT_SCHEMA_VERSION = "orion.neural_folio_cartography_input.v1"
INKLING2_V2_READ_MODEL_SCHEMA = "sno.neural_atlas_inkling2_model_atlas.v2"
INKLING2_V3_READ_MODEL_SCHEMA = "sno.neural_atlas_inkling2_model_atlas.v3"
INKLING2_V4_READ_MODEL_SCHEMA = "sno.neural_atlas_inkling2_model_atlas.v4"
INKLING2_SUPPORTED_READ_MODEL_SCHEMAS = (
    INKLING2_V2_READ_MODEL_SCHEMA,
    INKLING2_V3_READ_MODEL_SCHEMA,
    INKLING2_V4_READ_MODEL_SCHEMA,
)
INKLING2_ATLAS_ID_BY_SCHEMA = {
    INKLING2_V2_READ_MODEL_SCHEMA: "inkling2-mini-oq4e-mtp-v2-folio-spine",
    INKLING2_V3_READ_MODEL_SCHEMA: "inkling2-mini-oq4e-mtp-v3-folio-spine",
    INKLING2_V4_READ_MODEL_SCHEMA: "inkling2-mini-oq4e-mtp-v4-folio-spine",
}

_FORBIDDEN_RAW_KEYS = frozenset(
    {
        "weights",
        "spline_weights",
        "state_dict",
        "model_bytes",
        "onnx_bytes",
        "weights_b64",
        "parameters",
        "hidden_states",
        "activations",
        "logits",
        "prompt_text",
        "prompts",
        "token_ids",
        "raw_tokens",
        "embeddings",
    }
)


def _derive_family_tag(group_entry: dict[str, Any]) -> str:
    if bool(group_entry.get("is_negative_control", False)):
        return "negative_control"
    prompt_set_id = str(group_entry.get("prompt_set_id", "")).strip().lower()
    for prefix in (
        "chromatic_notes",
        "months_offset",
        "months",
        "weekdays",
        "day_of_week",
        "compass",
        "clock",
        "modular",
        "arithmetic",
        "hierarchy",
        "tree",
    ):
        if prompt_set_id.startswith(prefix):
            return prefix
    tokens = [tok for tok in prompt_set_id.split("_") if tok and not tok.startswith("v0")]
    if len(tokens) >= 2:
        return f"{tokens[0]}_{tokens[1]}"
    if tokens:
        return tokens[0]
    return str(group_entry.get("role", "opened_group"))


def _folio_id_for_visit(visit_index: int, layer_index: int | None, loop_pass: int) -> str:
    if layer_index is None:
        return f"visit-{visit_index:03d}-final-readout"
    return f"visit-{visit_index:03d}-layer-{layer_index:02d}-pass-{loop_pass}-entry"


def convert_inkling2_v2_read_model_to_folio_input(
    read_model: dict[str, Any],
) -> dict[str, Any]:
    """Convert an Inkling2 Model Atlas v2/v3/v4 read model to Cartography folio input.

    The function name is kept for backwards compatibility; the v2, v3, and v4
    read-model schema versions are accepted.
    """
    schema_version = str(read_model.get("schema_version", ""))
    if schema_version not in INKLING2_SUPPORTED_READ_MODEL_SCHEMAS:
        raise ValueError(
            f"Expected schema_version in {list(INKLING2_SUPPORTED_READ_MODEL_SCHEMAS)!r}, "
            f"got {read_model.get('schema_version')!r}"
        )
    if bool(read_model.get("raw_payloads_included", False)):
        raise ValueError("Read model must have raw_payloads_included == False")

    captured_visits = sorted(
        list(read_model.get("captured_visit_vectors", [])),
        key=lambda item: int(item["visit_index"]),
    )
    if not captured_visits:
        raise ValueError("Read model contains no captured_visit_vectors")

    visit_meta_by_idx = {
        int(item["visit_index"]): dict(item) for item in read_model.get("visits", [])
    }
    layer_meta_by_idx = {
        int(item["layer_index"]): dict(item) for item in read_model.get("layers", [])
    }

    # Build canonical anchor roster from visit 1 (or first visit with full group roster)
    roster_source = max(captured_visits, key=lambda item: len(item.get("group_vectors", [])))
    anchors: list[dict[str, Any]] = []
    for gv in sorted(roster_source.get("group_vectors", []), key=lambda g: str(g["group_id"])):
        anchors.append(
            {
                "anchor_id": str(gv["group_id"]),
                "family": _derive_family_tag(gv),
                "role": str(gv.get("role", "opened")),
                "is_negative_control": bool(gv.get("is_negative_control", False)),
            }
        )

    prelude_indices = set(
        int(v)
        for v in read_model.get("visit_coverage", {}).get("identical_prelude_visit_indices", [6, 18, 30])
    )

    folio_id_by_visit: dict[int, str] = {}
    for cv in captured_visits:
        v_idx = int(cv["visit_index"])
        l_raw = cv.get("layer_index")
        l_idx = None if l_raw is None else int(l_raw)
        l_pass = int(cv.get("loop_pass") or 0)
        folio_id_by_visit[v_idx] = _folio_id_for_visit(v_idx, l_idx, l_pass)

    prelude_exit_folio_id = folio_id_by_visit.get(5)
    visits_out: list[dict[str, Any]] = []

    for cv in captured_visits:
        v_idx = int(cv["visit_index"])
        v_meta = visit_meta_by_idx.get(v_idx, {})
        l_raw = cv.get("layer_index")
        l_idx = None if l_raw is None else int(l_raw)
        l_meta = layer_meta_by_idx.get(l_idx, {}) if l_idx is not None else {}
        l_pass = int(cv.get("loop_pass") or 0)
        block_raw = str(cv.get("block") or v_meta.get("block") or "layer")
        block_role = "readout" if block_raw == "final_readout" else block_raw
        fid = folio_id_by_visit[v_idx]

        # Wire upstream spine state accurately across loop resets:
        # Visits 6, 18, and 30 all enter the loop core directly from prelude exit (visit 5).
        if v_idx == 0:
            upstream_fid = None
        elif v_idx in prelude_indices and prelude_exit_folio_id is not None:
            upstream_fid = prelude_exit_folio_id
        else:
            upstream_fid = folio_id_by_visit.get(v_idx - 1)

        records_out: list[dict[str, Any]] = []
        measured_count = 0
        for gv in sorted(cv.get("group_vectors", []), key=lambda g: str(g["group_id"])):
            raw_status = str(gv.get("status", "NOT_MEASURED"))
            vec = gv.get("vector")
            if (
                raw_status == "MEASURED_VECTOR"
                and isinstance(vec, list)
                and len(vec) == 4
                and all(v is not None and math.isfinite(float(v)) for v in vec)
            ):
                measured_count += 1
                records_out.append(
                    {
                        "anchor_id": str(gv["group_id"]),
                        "status": "MEASURED",
                        "pse_v1": float(vec[0]),
                        "spearman_fidelity": float(vec[1]),
                        "lgd_v1": float(vec[2]),
                        "neighbor_edge_recall": float(vec[3]),
                    }
                )
            else:
                mapped_status = (
                    raw_status
                    if raw_status.startswith("ABSTAIN_")
                    else "ABSTAIN_IDENTICAL_UNIT_STATES"
                )
                records_out.append(
                    {
                        "anchor_id": str(gv["group_id"]),
                        "status": mapped_status,
                        "pse_v1": None,
                        "spearman_fidelity": None,
                        "lgd_v1": None,
                        "neighbor_edge_recall": None,
                    }
                )

        # Require >= 4 measured groups to fit a 2D B-spline surface; otherwise abstain folio cleanly
        raw_ev_state = str(v_meta.get("evidence_state", "MEASURED_AGGREGATE_PRESENT"))
        if raw_ev_state == "MEASURED_AGGREGATE_PRESENT" and measured_count >= 4:
            effective_ev_state = "MEASURED_AGGREGATE_PRESENT"
        elif measured_count > 0:
            effective_ev_state = "ABSTAINED_INSUFFICIENT_GROUP_SUPPORT"
        else:
            effective_ev_state = (
                raw_ev_state if raw_ev_state.startswith("ABSTAIN") else "ABSTAINED_IDENTICAL_UNIT_STATES"
            )

        quant = l_meta.get("expert_quantization") or {}
        arch_tags = {
            "attention_kind": str(v_meta.get("attention_kind") or l_meta.get("attention_kind") or "none"),
            "carrier": str(quant.get("mode", "affine_8bit")),
            "identical_prelude_state": bool(v_meta.get("identical_prelude_state", False)),
        }

        visits_out.append(
            {
                "folio_id": fid,
                "visit_index": v_idx,
                "physical_layer_index": l_idx,
                "block_role": block_role,
                "loop_pass": l_pass,
                "tap_stage": "final_readout" if l_idx is None else "visit_entry",
                "upstream_folio_id": upstream_fid,
                "evidence_state": effective_ev_state,
                "architecture_tags": arch_tags,
                "records": records_out,
            }
        )

    obs_frame = dict(read_model.get("observer_frame", {}))
    loop_arch = dict(read_model.get("architecture", {}).get("loop", {}))
    text_arch = dict(read_model.get("architecture", {}).get("text_architecture", {}))

    payload: dict[str, Any] = {
        "schema_version": FOLIO_INPUT_SCHEMA_VERSION,
        "atlas_id": INKLING2_ATLAS_ID_BY_SCHEMA[schema_version],
        "created_at": str(read_model.get("created_at", "2026-12-27T00:00:00Z")),
        "authority_state": "NO_AUTHORITY",
        "execution_authorized": False,
        "raw_payloads_included": False,
        "evidence_stage_ceiling": "E1",
        "source_read_model_ref": {
            "read_model_id": str(read_model.get("read_model_id", "")),
            "schema_version": str(read_model.get("schema_version", "")),
            "read_model_sha256": canonical_json_sha256(read_model),
        },
        "observer_frame": {
            "frame_id": str(obs_frame.get("observer_frame_id", "inkling2_final_token_formal_v1")),
            "system": str(obs_frame.get("system", "Inkling-2-Mini-oQ4e-mtp")),
            "primary_field_name": "PSE_v1",
            "primary_field_unit": "projection_shadow_error_v1",
        },
        "spine": {
            "total_physical_layers": int(text_arch.get("num_hidden_layers", 24)),
            "total_visits": len(visits_out),
            "loop_core_layers": list(
                read_model.get("loop_dynamics", {}).get("loop_core_layer_ids", list(range(6, 18)))
            ),
            "loop_passes": int(loop_arch.get("num_loop_passes", 3)),
            "identical_prelude_visits": sorted(prelude_indices),
            "identical_prelude_folio_ids": [
                folio_id_by_visit[idx] for idx in sorted(prelude_indices) if idx in folio_id_by_visit
            ],
        },
        "anchors": anchors,
        "visits": visits_out,
    }
    _validate_no_forbidden_keys(payload)
    return payload


def build_synthetic_3tap_folio_input(*, seed: int = 42) -> dict[str, Any]:
    """Build deterministic payload-free 3-tap (`visit_entry`, `post_attention`, `post_mlp`) input."""
    families = ["cyclic_temporal", "hierarchical_tree", "compositional_ops", "negative_control"]
    anchors: list[dict[str, Any]] = []
    coords: list[tuple[float, float]] = []
    for f_idx, fam in enumerate(families):
        base_angle = (2.0 * math.pi * f_idx) / len(families)
        for k_idx in range(5):
            aid = f"grp_{fam[:4]}_{k_idx:02d}"
            r = 0.32 + 0.11 * k_idx
            theta = base_angle + 0.24 * (k_idx - 2)
            anchors.append(
                {
                    "anchor_id": aid,
                    "family": fam,
                    "role": "negative_control" if fam == "negative_control" else "primary",
                    "is_negative_control": fam == "negative_control",
                }
            )
            coords.append(
                (
                    float(max(-0.86, min(0.86, r * math.cos(theta)))),
                    float(max(-0.86, min(0.86, r * math.sin(theta)))),
                )
            )

    def _rows(phase: float, attn_gain: float, mlp_gain: float, *, abstain: bool = False) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for idx, anchor in enumerate(anchors):
            if abstain:
                out.append(
                    {
                        "anchor_id": anchor["anchor_id"],
                        "status": "ABSTAIN_IDENTICAL_UNIT_STATES",
                        "pse_v1": None,
                        "spearman_fidelity": None,
                        "lgd_v1": None,
                        "neighbor_edge_recall": None,
                    }
                )
                continue
            u, w = coords[idx]
            ridge = attn_gain * math.exp(-((u - 0.35 * math.cos(phase)) ** 2 + (w + 0.25) ** 2) / 0.18)
            fold = mlp_gain * (0.5 + 0.5 * math.tanh(2.4 * (u * w - 0.12 * math.sin(phase))))
            pse = max(0.02, min(0.98, 0.14 + 0.42 * ridge + 0.28 * fold + 0.001 * (seed % 7)))
            spearman = max(0.05, min(0.99, 0.95 - 0.65 * pse))
            lgd = max(0.01, min(0.95, 0.08 + 0.55 * abs(u - w) * attn_gain + 0.18 * fold))
            recall = max(0.10, min(0.99, 0.93 - 0.52 * pse))
            out.append(
                {
                    "anchor_id": anchor["anchor_id"],
                    "status": "MEASURED",
                    "pse_v1": round(pse, 8),
                    "spearman_fidelity": round(spearman, 8),
                    "lgd_v1": round(lgd, 8),
                    "neighbor_edge_recall": round(recall, 8),
                }
            )
        return out

    prelude_rows = _rows(0.6, 0.45, 0.30)
    post_mlp_rows = _rows(1.15, 0.78, 0.74)
    visits = [
        {
            "folio_id": "v00-l00-p0-entry",
            "visit_index": 0,
            "physical_layer_index": 0,
            "block_role": "prelude",
            "loop_pass": 0,
            "tap_stage": "visit_entry",
            "upstream_folio_id": None,
            "evidence_state": "ABSTAINED_IDENTICAL_UNIT_STATES",
            "architecture_tags": {"attention_kind": "sliding_window", "carrier": "nvfp4"},
            "records": _rows(0.0, 0.0, 0.0, abstain=True),
        },
        {
            "folio_id": "v01-l01-p0-entry",
            "visit_index": 1,
            "physical_layer_index": 1,
            "block_role": "prelude",
            "loop_pass": 0,
            "tap_stage": "visit_entry",
            "upstream_folio_id": None,
            "evidence_state": "MEASURED_AGGREGATE_PRESENT",
            "architecture_tags": {"attention_kind": "sliding_window", "carrier": "nvfp4"},
            "records": _rows(0.3, 0.35, 0.22),
        },
        {
            "folio_id": "v02-l02-p0-entry",
            "visit_index": 2,
            "physical_layer_index": 2,
            "block_role": "loop_core",
            "loop_pass": 0,
            "tap_stage": "visit_entry",
            "upstream_folio_id": "v01-l01-p0-entry",
            "evidence_state": "MEASURED_AGGREGATE_PRESENT",
            "architecture_tags": {"attention_kind": "full_attention", "carrier": "nvfp4"},
            "records": prelude_rows,
        },
        {
            "folio_id": "v02-l02-p0-post-attn",
            "visit_index": 2,
            "physical_layer_index": 2,
            "block_role": "loop_core",
            "loop_pass": 0,
            "tap_stage": "post_attention",
            "upstream_folio_id": "v02-l02-p0-entry",
            "evidence_state": "MEASURED_AGGREGATE_PRESENT",
            "architecture_tags": {"attention_kind": "full_attention", "carrier": "nvfp4"},
            "records": _rows(0.95, 0.82, 0.32),
        },
        {
            "folio_id": "v02-l02-p0-post-mlp",
            "visit_index": 2,
            "physical_layer_index": 2,
            "block_role": "loop_core",
            "loop_pass": 0,
            "tap_stage": "post_mlp",
            "upstream_folio_id": "v02-l02-p0-post-attn",
            "evidence_state": "MEASURED_AGGREGATE_PRESENT",
            "architecture_tags": {"attention_kind": "full_attention", "carrier": "nvfp4"},
            "records": post_mlp_rows,
        },
        {
            "folio_id": "v03-l03-p0-entry",
            "visit_index": 3,
            "physical_layer_index": 3,
            "block_role": "loop_core",
            "loop_pass": 0,
            "tap_stage": "visit_entry",
            "upstream_folio_id": "v02-l02-p0-post-mlp",
            "evidence_state": "MEASURED_AGGREGATE_PRESENT",
            "architecture_tags": {"attention_kind": "sliding_window", "carrier": "nvfp4"},
            "records": post_mlp_rows,
        },
        {
            "folio_id": "v04-l02-p1-entry",
            "visit_index": 4,
            "physical_layer_index": 2,
            "block_role": "loop_core",
            "loop_pass": 1,
            "tap_stage": "visit_entry",
            "upstream_folio_id": "v01-l01-p0-entry",
            "evidence_state": "MEASURED_AGGREGATE_PRESENT",
            "architecture_tags": {"attention_kind": "full_attention", "carrier": "nvfp4"},
            "records": prelude_rows,
        },
        {
            "folio_id": "v05-readout",
            "visit_index": 5,
            "physical_layer_index": None,
            "block_role": "readout",
            "loop_pass": 0,
            "tap_stage": "final_readout",
            "upstream_folio_id": "v04-l02-p1-entry",
            "evidence_state": "MEASURED_AGGREGATE_PRESENT",
            "architecture_tags": {"attention_kind": "none", "carrier": "affine_8bit"},
            "records": _rows(1.8, 0.40, 0.48),
        },
    ]
    return {
        "schema_version": FOLIO_INPUT_SCHEMA_VERSION,
        "atlas_id": "sno-synthetic-3tap-folio-specimen-v1",
        "created_at": "2026-12-27T00:00:00Z",
        "authority_state": "NO_AUTHORITY",
        "execution_authorized": False,
        "raw_payloads_included": False,
        "evidence_stage_ceiling": "E1",
        "observer_frame": {
            "frame_id": "synthetic_final_token_formal_v1_3tap",
            "system": "Synthetic-Looped-Transformer-3Tap",
            "primary_field_name": "PSE_v1",
            "primary_field_unit": "projection_shadow_error_v1",
        },
        "spine": {
            "total_physical_layers": 4,
            "total_visits": 6,
            "loop_core_layers": [2, 3],
            "loop_passes": 2,
            "identical_prelude_folio_ids": ["v02-l02-p0-entry", "v04-l02-p1-entry"],
        },
        "anchors": anchors,
        "visits": visits,
    }


def _validate_no_forbidden_keys(node: Any) -> None:
    if isinstance(node, dict):
        for key, val in node.items():
            if str(key) in _FORBIDDEN_RAW_KEYS:
                raise ValueError(f"Forbidden key {key!r} in folio export")
            _validate_no_forbidden_keys(val)
    elif isinstance(node, list):
        for item in node:
            _validate_no_forbidden_keys(item)


def export_folio_input_file(
    *,
    repo_root: Path,
    output_path: Path,
    read_model_path: Path | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Write payload-free folio cartography input JSON strictly outside the Git repository."""
    assert_path_outside_repo(output_path, repo_root=repo_root)
    if read_model_path is not None:
        read_model = load_json_object(read_model_path)
        payload = convert_inkling2_v2_read_model_to_folio_input(read_model)
    else:
        payload = build_synthetic_3tap_folio_input(seed=int(seed))
    write_json_object(output_path, payload)
    measured = sum(
        1 for v in payload["visits"] if v["evidence_state"] == "MEASURED_AGGREGATE_PRESENT"
    )
    return {
        "schema_version": "sno.neural_atlas_folio_export_receipt.v1",
        "valid": True,
        "authority_state": "NO_AUTHORITY",
        "execution_authorized": False,
        "raw_payloads_included": False,
        "atlas_id": payload["atlas_id"],
        "output_path": str(output_path),
        "canonical_sha256": canonical_json_sha256(payload),
        "anchor_count": len(payload["anchors"]),
        "visit_folio_count": len(payload["visits"]),
        "measured_folio_count": measured,
        "abstained_folio_count": len(payload["visits"]) - measured,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="ng-export-neural-atlas-folio-input",
        description="Export payload-free LLM spine folio inputs outside Git for Orion Cartography.",
    )
    parser.add_argument("--repo-root", type=Path, default=Path("."))
    parser.add_argument("--read-model", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--validate-synthetic", action="store_true", default=False)
    args = parser.parse_args(argv)

    if args.validate_synthetic:
        specimen = build_synthetic_3tap_folio_input(seed=int(args.seed))
        _validate_no_forbidden_keys(specimen)
        report = {
            "schema_version": "sno.neural_atlas_folio_export_validation.v1",
            "valid": True,
            "authority_state": "NO_AUTHORITY",
            "execution_authorized": False,
            "raw_payloads_included": False,
            "atlas_id": specimen["atlas_id"],
            "visit_folio_count": len(specimen["visits"]),
            "anchor_count": len(specimen["anchors"]),
            "canonical_sha256": canonical_json_sha256(specimen),
        }
        emit_validation_result(report)
        return 0

    if args.output is None:
        report = {
            "schema_version": "sno.neural_atlas_folio_export_validation.v1",
            "valid": False,
            "errors": ["output_path_required_unless_validate_synthetic"],
        }
        emit_validation_result(report)
        return 0

    try:
        receipt = export_folio_input_file(
            repo_root=args.repo_root.resolve(),
            output_path=args.output.expanduser().resolve(),
            read_model_path=args.read_model.expanduser().resolve() if args.read_model else None,
            seed=int(args.seed),
        )
    except Exception as exc:  # noqa: BLE001
        emit_validation_result(
            {
                "schema_version": "sno.neural_atlas_folio_export_validation.v1",
                "valid": False,
                "errors": [str(exc)],
            }
        )
        return 1
    print(json.dumps(receipt, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
