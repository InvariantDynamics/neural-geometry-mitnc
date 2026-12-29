from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_tomology_layer_profile import build_layer_profile
from neural_geometry.cyclic_tomology_pattern_catalog import (
    build_pattern_catalog,
    main,
    package_main,
    validate_catalog_package,
    validate_main,
    write_catalog_package,
)


def sample_atlas() -> dict[str, Any]:
    rows = []
    for layer, frame, full_r2, cycle, line in [
        (0, "cycle_distance", 0.20, 0.18, 0.01),
        (6, "line_distance", 0.35, 0.05, 0.25),
    ]:
        rows.append(
            {
                "model_key": "pythia-test",
                "benchmark_id": "cyclic_weekday_month_local_benchmark_v0",
                "prompt_set_id": "months_v0",
                "concept_family": "month_cyclic_order",
                "ground_truth_topology": "S1",
                "layer_index": layer,
                "metric": "cosine_distance",
                "dominant_frame": frame,
                "dominant_frame_r2": full_r2 - 0.01,
                "full_r2": full_r2,
                "cross_validated_r2": full_r2 - 0.05,
                "cycle_delta_r2_after_identity_and_line": 0.01,
                "cycle_share": cycle,
                "line_share": line,
                "identity_share": 0.02,
                "shared_collinear_explained_share": 0.03 + float(layer) / 100.0,
                "unexplained_residual_share": 1.0 - full_r2,
                "source_report": "decomposition.json",
            }
        )
    return {
        "schema_version": "sno.cyclic_structural_abstraction_tomography_atlas.v0",
        "claim_classification": "diagnostic_not_benchmark_claim",
        "rows": rows,
    }


def stable_atlas(frame: str, *, cycle_delta: float = 0.0, line_delta: float = 0.0) -> dict[str, Any]:
    first_cycle = 0.24
    first_line = 0.12
    rows = []
    for layer, cycle, line in [
        (0, first_cycle, first_line),
        (6, first_cycle + cycle_delta, first_line + line_delta),
    ]:
        rows.append(
            {
                "model_key": "pythia-test",
                "benchmark_id": "cyclic_weekday_month_local_benchmark_v0",
                "prompt_set_id": "stable_v0",
                "concept_family": "stable_control",
                "ground_truth_topology": "diagnostic_control",
                "layer_index": layer,
                "metric": "cosine_distance",
                "dominant_frame": frame,
                "dominant_frame_r2": 0.20,
                "full_r2": 0.25,
                "cross_validated_r2": 0.20,
                "cycle_delta_r2_after_identity_and_line": 0.0,
                "cycle_share": cycle,
                "line_share": line,
                "identity_share": 0.01,
                "shared_collinear_explained_share": 0.02,
                "unexplained_residual_share": 0.75,
                "source_report": "decomposition.json",
            }
        )
    return {
        "schema_version": "sno.cyclic_structural_abstraction_tomography_atlas.v0",
        "claim_classification": "diagnostic_not_benchmark_claim",
        "rows": rows,
    }


def test_pattern_catalog_classifies_transition_without_payloads() -> None:
    layer_profile = build_layer_profile(sample_atlas())
    catalog = build_pattern_catalog(layer_profile)
    serialized = json.dumps(catalog, sort_keys=True)
    item = catalog["profile_patterns"][0]
    pattern_ids = {pattern["pattern_id"] for pattern in item["assigned_patterns"]}

    assert catalog["schema_version"] == "sno.cyclic_tomology_pattern_catalog.v0"
    assert catalog["diagnostic_name"] == "structural_abstraction_tomology_pattern_catalog"
    assert catalog["profile_count"] == 1
    assert item["primary_pattern"] == "cycle_to_line_flattening"
    assert "frame_transition" in pattern_ids
    assert "line_emergence" in pattern_ids
    assert "cycle_to_line_flattening" in pattern_ids
    assert item["switch_count"] == 1
    assert item["dominant_sequence"][0]["dominant_frame"] == "cycle_distance"
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized


def test_pattern_catalog_does_not_call_stable_cycle_emergent() -> None:
    catalog = build_pattern_catalog(build_layer_profile(stable_atlas("cycle_distance", cycle_delta=-0.02)))
    item = catalog["profile_patterns"][0]
    pattern_ids = {pattern["pattern_id"] for pattern in item["assigned_patterns"]}

    assert item["primary_pattern"] == "stable_frame"
    assert "stable_frame" in pattern_ids
    assert "cycle_emergence" not in pattern_ids


def test_pattern_catalog_does_not_call_stable_line_emergent() -> None:
    catalog = build_pattern_catalog(build_layer_profile(stable_atlas("line_distance", line_delta=0.0)))
    item = catalog["profile_patterns"][0]
    pattern_ids = {pattern["pattern_id"] for pattern in item["assigned_patterns"]}

    assert item["primary_pattern"] == "stable_frame"
    assert "stable_frame" in pattern_ids
    assert "line_emergence" not in pattern_ids


def test_pattern_catalog_cli_writes_outside_repo(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    profile_path = tmp_path / "layer_profile.json"
    output_path = tmp_path / "pattern_catalog.json"
    profile_path.write_text(json.dumps(build_layer_profile(sample_atlas()), indent=2, sort_keys=True) + "\n")

    main(["--repo-root", str(Path.cwd()), "--layer-profile", str(profile_path), "--output", str(output_path)])

    output = capsys.readouterr().out
    payload = json.loads(output_path.read_text())
    assert '"valid": true' in output
    assert payload["profile_count"] == 1


def test_pattern_catalog_package_validation_rejects_json_payload_markers(tmp_path: Path) -> None:
    catalog = build_pattern_catalog(build_layer_profile(sample_atlas()))
    report_dir = tmp_path / "pattern_catalog_package"
    write_catalog_package(catalog, report_dir)

    assert validate_catalog_package(report_dir)["valid"] is True
    json_path = report_dir / "tomology_pattern_catalog.json"
    tampered = json.loads(json_path.read_text())
    tampered["profile_patterns"][0]["raw_marker"] = "prompt_text"
    json_path.write_text(json.dumps(tampered, indent=2, sort_keys=True) + "\n")

    invalid = validate_catalog_package(report_dir)
    assert invalid["valid"] is False
    assert "prohibited_raw_or_claim_text_present" in invalid["errors"]


def test_pattern_catalog_package_cli_writes_and_validates(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    profile_path = tmp_path / "layer_profile.json"
    report_dir = tmp_path / "pattern_catalog_package"
    profile_path.write_text(json.dumps(build_layer_profile(sample_atlas()), indent=2, sort_keys=True) + "\n")

    package_main(["--repo-root", str(Path.cwd()), "--layer-profile", str(profile_path), "--output-dir", str(report_dir)])
    validate_main(["--report-dir", str(report_dir)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert (report_dir / "tomology_pattern_catalog.json").exists()
    assert (report_dir / "tomology_pattern_catalog.md").exists()
