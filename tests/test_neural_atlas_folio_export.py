from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest

from neural_geometry.neural_atlas_folio_export import (
    FOLIO_INPUT_SCHEMA_VERSION,
    INKLING2_V2_READ_MODEL_SCHEMA,
    INKLING2_V3_READ_MODEL_SCHEMA,
    INKLING2_V4_READ_MODEL_SCHEMA,
    build_synthetic_3tap_folio_input,
    convert_inkling2_v2_read_model_to_folio_input,
    export_folio_input_file,
    main,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _synthetic_inkling2_read_model(
    schema_version: str = INKLING2_V2_READ_MODEL_SCHEMA,
) -> dict[str, Any]:
    groups = [
        ("g4_v04__chromatic_notes_v0", "chromatic_notes_v0", "primary", False),
        ("g4_v04__chromatic_notes_shuffled_v0", "chromatic_notes_shuffled_v0", "shortcut_training", True),
        ("g4_v04__months_offset_v0", "months_offset_v0", "primary", False),
        ("g4_v04__weekdays_v0", "weekdays_v0", "primary", False),
        ("g4_v04__compass_v0", "compass_v0", "primary", False),
        ("g4_v04__modular_add_v0", "modular_add_v0", "primary", False),
    ]

    visits_meta = []
    captured_vectors = []
    prelude_vec_map = {
        gid: [0.22 + 0.03 * i, 0.88 - 0.04 * i, 0.19 + 0.02 * i, 0.81 - 0.02 * i]
        for i, (gid, _, _, _) in enumerate(groups)
    }

    schedule = [
        (0, 0, 0, "prelude", False),
        (5, 5, 0, "prelude", False),
        (6, 6, 0, "loop_core", True),
        (7, 7, 0, "loop_core", False),
        (18, 6, 1, "loop_core", True),
        (30, 6, 2, "loop_core", True),
        (48, None, 0, "final_readout", False),
    ]

    for v_idx, l_idx, l_pass, block, ident_prelude in schedule:
        gvs = []
        measured_cnt = 0
        abstained_cnt = 0
        for i, (gid, psid, role, is_neg) in enumerate(groups):
            # Mirror real Inkling-2 v2 visit 0 where only 2 groups are measured and rest abstain
            if v_idx == 0 and i >= 2:
                abstained_cnt += 1
                gvs.append(
                    {
                        "group_id": gid,
                        "prompt_set_id": psid,
                        "role": role,
                        "is_negative_control": is_neg,
                        "status": "ABSTAIN_IDENTICAL_UNIT_STATES",
                        "vector": None,
                    }
                )
            else:
                measured_cnt += 1
                vec = (
                    list(prelude_vec_map[gid])
                    if ident_prelude
                    else [
                        0.15 + 0.02 * i + 0.005 * v_idx,
                        0.90 - 0.03 * i,
                        0.12 + 0.025 * i + 0.004 * l_pass,
                        0.85 - 0.02 * i,
                    ]
                )
                gvs.append(
                    {
                        "group_id": gid,
                        "prompt_set_id": psid,
                        "role": role,
                        "is_negative_control": is_neg,
                        "status": "MEASURED_VECTOR",
                        "vector": vec,
                    }
                )
        visits_meta.append(
            {
                "visit_index": v_idx,
                "layer_index": l_idx,
                "loop_pass": l_pass,
                "block": block,
                "attention_kind": "full_attention" if l_idx == 5 else "sliding_window",
                "identical_prelude_state": ident_prelude,
                "evidence_state": "MEASURED_AGGREGATE_PRESENT",
            }
        )
        captured_vectors.append(
            {
                "visit_index": v_idx,
                "layer_index": l_idx,
                "loop_pass": l_pass,
                "block": block,
                "group_count": len(groups),
                "measured_group_count": measured_cnt,
                "abstained_group_count": abstained_cnt,
                "group_vectors": gvs,
            }
        )

    return {
        "schema_version": schema_version,
        "read_model_id": "test_inkling2_v2_read_model",
        "created_at": "2026-12-27T00:00:00Z",
        "raw_payloads_included": False,
        "observer_frame": {
            "observer_frame_id": "inkling2_final_token_formal_v1",
            "system": "Inkling-2-Mini-oQ4e-mtp",
        },
        "architecture": {
            "text_architecture": {"num_hidden_layers": 24},
            "loop": {"num_loop_passes": 3},
        },
        "loop_dynamics": {"loop_core_layer_ids": list(range(6, 18))},
        "visit_coverage": {"identical_prelude_visit_indices": [6, 18, 30]},
        "layers": [
            {
                "layer_index": idx,
                "attention_kind": "full_attention" if idx in {5, 11, 17, 23} else "sliding_window",
                "expert_quantization": {"mode": "nvfp4" if idx < 20 else "affine"},
            }
            for idx in range(24)
        ],
        "visits": visits_meta,
        "captured_visit_vectors": captured_vectors,
    }


def test_convert_inkling2_v2_wires_loop_prelude_and_abstains_sparse_visit0() -> None:
    rm = _synthetic_inkling2_v2_read_model()
    exported = convert_inkling2_v2_read_model_to_folio_input(rm)

    assert exported["schema_version"] == FOLIO_INPUT_SCHEMA_VERSION
    assert exported["atlas_id"] == "inkling2-mini-oq4e-mtp-v2-folio-spine"
    assert exported["authority_state"] == "NO_AUTHORITY"
    assert exported["execution_authorized"] is False
    assert exported["raw_payloads_included"] is False
    assert "mlx" not in sys.modules
    assert "omlx" not in sys.modules

    by_visit = {v["visit_index"]: v for v in exported["visits"]}
    # Visit 0 had only 2 measured groups (< 4), so folio abstains cleanly instead of fitting 2 points
    assert by_visit[0]["evidence_state"] == "ABSTAINED_INSUFFICIENT_GROUP_SUPPORT"

    # Visits 6, 18, and 30 all wire upstream to prelude exit (visit 5)
    prelude_exit_id = by_visit[5]["folio_id"]
    for v_idx in (6, 18, 30):
        assert by_visit[v_idx]["upstream_folio_id"] == prelude_exit_id
        assert by_visit[v_idx]["evidence_state"] == "MEASURED_AGGREGATE_PRESENT"


def test_convert_inkling2_v3_wires_loop_prelude_and_uses_v3_atlas_id() -> None:
    rm = _synthetic_inkling2_read_model(INKLING2_V3_READ_MODEL_SCHEMA)
    exported = convert_inkling2_v2_read_model_to_folio_input(rm)

    assert exported["schema_version"] == FOLIO_INPUT_SCHEMA_VERSION
    assert exported["atlas_id"] == "inkling2-mini-oq4e-mtp-v3-folio-spine"
    assert exported["source_read_model_ref"]["schema_version"] == (
        INKLING2_V3_READ_MODEL_SCHEMA
    )
    assert exported["authority_state"] == "NO_AUTHORITY"
    assert exported["execution_authorized"] is False
    assert exported["raw_payloads_included"] is False
    assert "mlx" not in sys.modules
    assert "omlx" not in sys.modules

    by_visit = {v["visit_index"]: v for v in exported["visits"]}
    assert by_visit[0]["evidence_state"] == "ABSTAINED_INSUFFICIENT_GROUP_SUPPORT"
    prelude_exit_id = by_visit[5]["folio_id"]
    for v_idx in (6, 18, 30):
        assert by_visit[v_idx]["upstream_folio_id"] == prelude_exit_id
        assert by_visit[v_idx]["evidence_state"] == "MEASURED_AGGREGATE_PRESENT"


def test_convert_inkling2_v4_wires_loop_prelude_and_uses_v4_atlas_id() -> None:
    rm = _synthetic_inkling2_read_model(INKLING2_V4_READ_MODEL_SCHEMA)
    exported = convert_inkling2_v2_read_model_to_folio_input(rm)

    assert exported["schema_version"] == FOLIO_INPUT_SCHEMA_VERSION
    assert exported["atlas_id"] == "inkling2-mini-oq4e-mtp-v4-folio-spine"
    assert exported["source_read_model_ref"]["schema_version"] == (
        INKLING2_V4_READ_MODEL_SCHEMA
    )
    assert exported["authority_state"] == "NO_AUTHORITY"
    assert exported["execution_authorized"] is False
    assert exported["raw_payloads_included"] is False
    assert "mlx" not in sys.modules
    assert "omlx" not in sys.modules

    by_visit = {v["visit_index"]: v for v in exported["visits"]}
    assert by_visit[0]["evidence_state"] == "ABSTAINED_INSUFFICIENT_GROUP_SUPPORT"
    prelude_exit_id = by_visit[5]["folio_id"]
    for v_idx in (6, 18, 30):
        assert by_visit[v_idx]["upstream_folio_id"] == prelude_exit_id
        assert by_visit[v_idx]["evidence_state"] == "MEASURED_AGGREGATE_PRESENT"


def test_convert_rejects_unknown_schema_version() -> None:
    rm = _synthetic_inkling2_read_model("sno.neural_atlas_inkling2_model_atlas.v99")
    with pytest.raises(ValueError, match="Expected schema_version"):
        convert_inkling2_v2_read_model_to_folio_input(rm)


def test_convert_rejects_raw_payloads_included_for_v3() -> None:
    rm = _synthetic_inkling2_read_model(INKLING2_V3_READ_MODEL_SCHEMA)
    rm["raw_payloads_included"] = True
    with pytest.raises(ValueError, match="raw_payloads_included"):
        convert_inkling2_v2_read_model_to_folio_input(rm)


def test_convert_rejects_raw_payloads_included_for_v4() -> None:
    rm = _synthetic_inkling2_read_model(INKLING2_V4_READ_MODEL_SCHEMA)
    rm["raw_payloads_included"] = True
    with pytest.raises(ValueError, match="raw_payloads_included"):
        convert_inkling2_v2_read_model_to_folio_input(rm)


def _synthetic_inkling2_v2_read_model() -> dict[str, Any]:
    return _synthetic_inkling2_read_model(INKLING2_V2_READ_MODEL_SCHEMA)


def test_export_refuses_in_repo_output_and_writes_outside_repo(tmp_path: Path) -> None:
    inside_repo = REPO_ROOT / "tmp_forbidden_folio_export.json"
    with pytest.raises(RuntimeError, match="refuse to write generated artifacts inside repo"):
        export_folio_input_file(repo_root=REPO_ROOT, output_path=inside_repo)
    assert not inside_repo.exists()

    outside = tmp_path / "folio_input.json"
    receipt = export_folio_input_file(repo_root=REPO_ROOT, output_path=outside, seed=42)
    assert receipt["valid"] is True
    assert outside.exists()
    loaded = json.loads(outside.read_text(encoding="utf-8"))
    assert loaded["schema_version"] == FOLIO_INPUT_SCHEMA_VERSION


def test_cli_validate_synthetic_exits_zero(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["--validate-synthetic"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] is True
    assert payload["authority_state"] == "NO_AUTHORITY"
    assert len(build_synthetic_3tap_folio_input()["visits"]) == 8
