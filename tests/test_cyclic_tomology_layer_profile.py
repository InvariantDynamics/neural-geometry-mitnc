from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_tomology_layer_profile import (
    build_layer_profile,
    main,
    package_main,
    validate_main,
    validate_profile_package,
    write_profile_package,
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


def test_build_layer_profile_tracks_frame_shift_without_payloads() -> None:
    profile = build_layer_profile(sample_atlas())
    serialized = json.dumps(profile, sort_keys=True)
    item = profile["profiles"][0]

    assert profile["schema_version"] == "sno.cyclic_tomology_layer_profile.v0"
    assert profile["diagnostic_name"] == "structural_abstraction_tomology_layer_profile"
    assert profile["profile_count"] == 1
    assert profile["dominant_frame_changed_profile_count"] == 1
    assert item["emergence_summary"]["first_dominant_frame"] == "cycle_distance"
    assert item["emergence_summary"]["last_dominant_frame"] == "line_distance"
    assert item["emergence_summary"]["line_share_delta_last_minus_first"] > 0.0
    assert item["emergence_summary"]["shared_collinear_explained_delta_last_minus_first"] > 0.0
    assert "cosine_distance_matrix" not in serialized
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized


def test_layer_profile_cli_writes_outside_repo(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    atlas_path = tmp_path / "atlas.json"
    output_path = tmp_path / "layer_profile.json"
    atlas_path.write_text(json.dumps(sample_atlas(), indent=2, sort_keys=True) + "\n")

    main(["--repo-root", str(Path.cwd()), "--atlas", str(atlas_path), "--output", str(output_path)])

    output = capsys.readouterr().out
    payload = json.loads(output_path.read_text())
    assert '"valid": true' in output
    assert payload["profile_count"] == 1


def test_layer_profile_package_validation_rejects_json_payload_markers(tmp_path: Path) -> None:
    profile = build_layer_profile(sample_atlas())
    report_dir = tmp_path / "layer_profile_package"
    write_profile_package(profile, report_dir)

    assert validate_profile_package(report_dir)["valid"] is True
    json_path = report_dir / "tomology_layer_profile.json"
    tampered = json.loads(json_path.read_text())
    tampered["profiles"][0]["raw_marker"] = "prompt_text"
    json_path.write_text(json.dumps(tampered, indent=2, sort_keys=True) + "\n")

    invalid = validate_profile_package(report_dir)
    assert invalid["valid"] is False
    assert "prohibited_raw_or_claim_text_present" in invalid["errors"]


def test_layer_profile_package_cli_writes_and_validates(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    atlas_path = tmp_path / "atlas.json"
    report_dir = tmp_path / "layer_profile_package"
    atlas_path.write_text(json.dumps(sample_atlas(), indent=2, sort_keys=True) + "\n")

    package_main(["--repo-root", str(Path.cwd()), "--atlas", str(atlas_path), "--output-dir", str(report_dir)])
    validate_main(["--report-dir", str(report_dir)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert (report_dir / "tomology_layer_profile.json").exists()
    assert (report_dir / "tomology_layer_profile.md").exists()
