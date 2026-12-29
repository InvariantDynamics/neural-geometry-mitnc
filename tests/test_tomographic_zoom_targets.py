from __future__ import annotations

import json
from pathlib import Path

import pytest

from neural_geometry.tomographic_zoom_targets import (
    ZOOM_TARGETS_SCHEMA_VERSION,
    build_zoom_targets,
    main,
    validate_main,
    validate_zoom_targets,
)


MODELS = ["pythia70m", "pythia160m", "pythia410m"]


def row(model: str, panel: str, role: str, family: str, passed: bool, spearman: float, layer: int = 3) -> dict[str, object]:
    return {
        "frame_id": f"{model}__{panel}",
        "model_key": model,
        "prompt_set_id": panel,
        "role": role,
        "panel_family": family,
        "run_id": f"run_{model}_{panel}",
        "layer_indices": [layer],
        "exploratory_gate_passed": passed,
        "best_metric": {
            "layer_index": layer,
            "metric": "euclidean_distance",
            "observed_spearman": spearman,
            "permutation_percentile": 1.0 if passed else 0.1,
            "passed_exploratory_gate": passed,
        },
        "prompt_payload_persisted": False,
        "raw_payload_content_rendered": False,
    }


def sample_readout() -> dict[str, object]:
    panels = [
        ("weekdays_v0", "known_geometry_positive", "lexical_cycle", True, 0.72),
        ("weekdays_shuffled_labels_v0", "shuffled_control", "lexical_cycle", False, -0.1),
        ("months_v0", "known_geometry_positive", "lexical_cycle", True, 0.65),
        ("months_shuffled_labels_v0", "shuffled_control", "lexical_cycle", False, 0.0),
        ("letters_multitemplate_v0", "known_geometry_positive", "line_order", True, 0.52),
        ("letters_multitemplate_shuffled_labels_v0", "shuffled_control", "line_order", False, 0.01),
        ("months_offset_addition_multitemplate_answered_v0", "answer_visible_upper_bound", "answer_identity_geometry", True, 0.8),
        (
            "months_offset_addition_multitemplate_answered_shuffled_labels_v0",
            "shuffled_control",
            "answer_identity_geometry",
            False,
            -0.05,
        ),
        ("months_offset_addition_multitemplate_v0", "operation_probe_positive", "operation_result_geometry", False, -0.02),
        (
            "months_offset_addition_multitemplate_shuffled_labels_v0",
            "shuffled_control",
            "operation_result_geometry",
            False,
            -0.03,
        ),
        ("months_offset_addition_multitemplate_choices_v0", "answer_choice_operation_probe", "operation_result_geometry", False, -0.04),
        (
            "months_offset_addition_multitemplate_choices_shuffled_labels_v0",
            "shuffled_control",
            "operation_result_geometry",
            False,
            -0.05,
        ),
    ]
    rows = [row(model, panel, role, family, passed, spearman, layer=3 + index) for model in MODELS for index, (panel, role, family, passed, spearman) in enumerate(panels)]
    return {
        "schema_version": "sno.tomographic_scan_readout.v0",
        "scan_id": "test_scan_v0",
        "planned_observer_frame_count": len(rows),
        "observed_frame_count": len(rows),
        "missing_frame_count": 0,
        "exploratory_gate_pass_count": sum(1 for item in rows if item["exploratory_gate_passed"] is True),
        "exploratory_gate_fail_count": sum(1 for item in rows if item["exploratory_gate_passed"] is False),
        "rows": rows,
        "missing_frames": [],
    }


def test_build_zoom_targets_ranks_landmarks_and_null_boundaries_without_overclaiming() -> None:
    report = build_zoom_targets(readout=sample_readout())
    serialized = json.dumps(report, sort_keys=True).lower()

    assert report["schema_version"] == ZOOM_TARGETS_SCHEMA_VERSION
    assert report["missing_frame_count"] == 0
    assert report["target_count"] >= 5
    assert report["targets"][0]["priority"] == "high"
    target_ids = {target["zoom_target_id"] for target in report["targets"]}
    assert "stable_known_geometry_landmarks_v0" in target_ids
    assert "answer_visible_identity_upper_bound_v0" in target_ids
    assert "operation_probe_null_boundary_v0" in target_ids
    assert "model_scale_signature_trends_v0" in target_ids
    assert "default_layer_policy_refinement_v0" in target_ids
    assert report["panel_summaries"]["weekdays_v0"]["all_models_passed"] is True
    assert report["panel_summaries"]["weekdays_shuffled_labels_v0"]["all_models_failed"] is True
    assert "validated sno" not in serialized
    assert "proves arithmetic" not in serialized

    validation = validate_zoom_targets(report)
    assert validation["valid"] is True
    assert validation["target_count"] == report["target_count"]


def test_validate_zoom_targets_rejects_incomplete_readout_and_claim_overreach() -> None:
    report = build_zoom_targets(readout=sample_readout())
    report["missing_frame_count"] = 1
    with pytest.raises(ValueError, match="missing_frame_count=0"):
        validate_zoom_targets(report)

    report = build_zoom_targets(readout=sample_readout())
    report["limitations"].append("validated SNO production ready")
    with pytest.raises(ValueError, match="prohibited claim"):
        validate_zoom_targets(report)


def test_zoom_targets_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    readout_path = tmp_path / "readout.json"
    output_path = tmp_path / "targets.json"
    readout_path.write_text(json.dumps(sample_readout(), indent=2, sort_keys=True) + "\n")

    main(["--repo-root", str(Path.cwd()), "--readout", str(readout_path), "--output", str(output_path)])
    validate_main(["--targets", str(output_path)])

    stdout = capsys.readouterr().out
    payload = json.loads(output_path.read_text())
    assert '"valid": true' in stdout
    assert payload["target_count"] >= 5
    assert payload["targets"][0]["recommended_next_resolution"] == "Z2_REGIONAL_TOMOLOGY"
