from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_tomology_open_registry import (
    build_open_registry,
    main,
    package_main,
    validate_main,
    validate_registry_package,
    write_registry_package,
)
from neural_geometry.cyclic_tomology_layer_profile import build_layer_profile
from neural_geometry.cyclic_tomology_pattern_catalog import build_pattern_catalog
from neural_geometry.cyclic_tomology_transition_matrix import build_transition_matrix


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


def registry_inputs() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    layer_profile = build_layer_profile(sample_atlas())
    pattern_catalog = build_pattern_catalog(layer_profile)
    transition_matrix = build_transition_matrix(pattern_catalog)
    return layer_profile, pattern_catalog, transition_matrix


def test_open_registry_preserves_open_set_signatures_without_payloads() -> None:
    layer_profile, pattern_catalog, transition_matrix = registry_inputs()
    registry = build_open_registry(layer_profile, pattern_catalog, transition_matrix)
    serialized = json.dumps(registry, sort_keys=True)
    row = registry["structural_signatures"][0]

    assert registry["schema_version"] == "sno.cyclic_tomology_open_registry.v0"
    assert registry["diagnostic_name"] == "open_set_tomology_registry"
    assert registry["structural_signature_count"] == 1
    assert registry["observer_frame_registry"]
    assert row["signature_id"] == "pythia-test__months_v0"
    assert row["open_set_status"] in {"known_compatible", "mixed_compatible", "ambiguous_low_margin", "novel_candidate", "insufficient_evidence"}
    assert row["compatible_frames"]
    assert row["structural_signature"]["primary_pattern"] == "cycle_to_line_flattening"
    assert registry["claim_ledger"]
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized


def test_open_registry_cli_writes_outside_repo(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    layer_profile, pattern_catalog, transition_matrix = registry_inputs()
    layer_path = tmp_path / "layer_profile.json"
    pattern_path = tmp_path / "pattern_catalog.json"
    transition_path = tmp_path / "transition_matrix.json"
    output_path = tmp_path / "open_registry.json"
    layer_path.write_text(json.dumps(layer_profile, indent=2, sort_keys=True) + "\n")
    pattern_path.write_text(json.dumps(pattern_catalog, indent=2, sort_keys=True) + "\n")
    transition_path.write_text(json.dumps(transition_matrix, indent=2, sort_keys=True) + "\n")

    main([
        "--repo-root",
        str(Path.cwd()),
        "--layer-profile",
        str(layer_path),
        "--pattern-catalog",
        str(pattern_path),
        "--transition-matrix",
        str(transition_path),
        "--output",
        str(output_path),
    ])

    output = capsys.readouterr().out
    payload = json.loads(output_path.read_text())
    assert '"valid": true' in output
    assert payload["structural_signature_count"] == 1


def test_open_registry_package_validation_rejects_json_payload_markers(tmp_path: Path) -> None:
    registry = build_open_registry(*registry_inputs())
    report_dir = tmp_path / "open_registry_package"
    write_registry_package(registry, report_dir)

    assert validate_registry_package(report_dir)["valid"] is True
    json_path = report_dir / "open_tomology_registry.json"
    tampered = json.loads(json_path.read_text())
    tampered["structural_signatures"][0]["raw_marker"] = "prompt_text"
    json_path.write_text(json.dumps(tampered, indent=2, sort_keys=True) + "\n")

    invalid = validate_registry_package(report_dir)
    assert invalid["valid"] is False
    assert "prohibited_raw_or_claim_text_present" in invalid["errors"]


def test_open_registry_package_cli_writes_and_validates(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    layer_profile, pattern_catalog, transition_matrix = registry_inputs()
    layer_path = tmp_path / "layer_profile.json"
    pattern_path = tmp_path / "pattern_catalog.json"
    transition_path = tmp_path / "transition_matrix.json"
    report_dir = tmp_path / "open_registry_package"
    layer_path.write_text(json.dumps(layer_profile, indent=2, sort_keys=True) + "\n")
    pattern_path.write_text(json.dumps(pattern_catalog, indent=2, sort_keys=True) + "\n")
    transition_path.write_text(json.dumps(transition_matrix, indent=2, sort_keys=True) + "\n")

    package_main([
        "--repo-root",
        str(Path.cwd()),
        "--layer-profile",
        str(layer_path),
        "--pattern-catalog",
        str(pattern_path),
        "--transition-matrix",
        str(transition_path),
        "--output-dir",
        str(report_dir),
    ])
    validate_main(["--report-dir", str(report_dir)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert (report_dir / "open_tomology_registry.json").exists()
    assert (report_dir / "open_tomology_registry.md").exists()
