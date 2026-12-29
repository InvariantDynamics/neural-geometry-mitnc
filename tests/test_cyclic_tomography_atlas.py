from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_tomography_atlas import (
    build_tomography_atlas,
    main,
    package_main,
    render_markdown,
    validate_atlas_package,
    validate_main,
    write_atlas_package,
)


def sample_decomposition_report(model_key: str = "pythia-test") -> dict[str, Any]:
    return {
        "schema_version": "sno.cyclic_abstraction_decomposition_diagnostics.v0",
        "benchmark_id": "cyclic_weekday_month_local_benchmark_v0",
        "claim_classification": "diagnostic_not_benchmark_claim",
        "model_ref": {"model_key": model_key},
        "families": [
            {
                "prompt_set_id": "months_v0",
                "concept_family": "month_cyclic_order",
                "ground_truth_topology": "S1",
                "layer_metric_decompositions": [
                    {
                        "layer_index": 16,
                        "metric": "cosine_distance",
                        "best_single_frame": "line_distance",
                        "best_single_frame_r2": 0.40,
                        "full_r2": 0.50,
                        "cross_validated_r2": 0.30,
                        "cycle_delta_r2_after_identity_and_line": 0.01,
                        "contribution_shares": {
                            "cycle_distance": 0.02,
                            "line_distance": 0.35,
                            "identity_control_geometry": 0.03,
                            "shared_collinear_explained": 0.10,
                            "unexplained_residual": 0.50,
                        },
                    },
                    {
                        "layer_index": 32,
                        "metric": "euclidean_distance",
                        "best_single_frame": "cycle_distance",
                        "best_single_frame_r2": 0.20,
                        "full_r2": 0.25,
                        "cross_validated_r2": 0.10,
                        "cycle_delta_r2_after_identity_and_line": 0.02,
                        "contribution_shares": {
                            "cycle_distance": 0.12,
                            "line_distance": 0.03,
                            "shared_collinear_explained": 0.10,
                            "unexplained_residual": 0.75,
                        },
                    },
                ],
            }
        ],
    }


def test_build_tomography_atlas_summarizes_best_rows_without_payloads(tmp_path: Path) -> None:
    source = tmp_path / "decomposition.json"
    report = sample_decomposition_report()
    source.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")

    atlas = build_tomography_atlas([(source, report)])
    serialized = json.dumps(atlas, sort_keys=True)

    assert atlas["schema_version"] == "sno.cyclic_structural_abstraction_tomography_atlas.v0"
    assert atlas["claim_classification"] == "diagnostic_not_benchmark_claim"
    assert atlas["row_count"] == 2
    assert atlas["best_family_row_count"] == 1
    assert atlas["dominant_frame_counts_best_rows"] == {"line_distance": 1}
    assert atlas["best_family_rows"][0]["full_r2"] == 0.50
    assert "cosine_distance_matrix" not in serialized
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized


def test_tomography_atlas_package_validation_rejects_claim_or_payload_markers(tmp_path: Path) -> None:
    atlas = build_tomography_atlas([(tmp_path / "decomposition.json", sample_decomposition_report())])
    report_dir = tmp_path / "atlas_package"
    write_atlas_package(atlas, report_dir)

    valid_report = validate_atlas_package(report_dir)
    assert valid_report["valid"] is True
    markdown = render_markdown(atlas)
    assert "Structural Abstraction Tomography Atlas" in markdown

    markdown_path = report_dir / "tomography_atlas.md"
    markdown_path.write_text(markdown_path.read_text() + "\nprompt_text production ready\n")
    invalid_report = validate_atlas_package(report_dir)

    assert invalid_report["valid"] is False
    assert "prohibited_raw_or_claim_text_present" in invalid_report["errors"]

    write_atlas_package(atlas, report_dir)
    json_path = report_dir / "tomography_atlas.json"
    tampered = json.loads(json_path.read_text())
    tampered["rows"][0]["raw_marker"] = "prompt_text"
    json_path.write_text(json.dumps(tampered, indent=2, sort_keys=True) + "\n")

    json_invalid_report = validate_atlas_package(report_dir)
    assert json_invalid_report["valid"] is False
    assert "prohibited_raw_or_claim_text_present" in json_invalid_report["errors"]


def test_tomography_atlas_cli_writes_outside_repo(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    report_path = tmp_path / "decomposition.json"
    output_path = tmp_path / "atlas" / "tomography_atlas.json"
    report_path.write_text(json.dumps(sample_decomposition_report(), indent=2, sort_keys=True) + "\n")

    main([
        "--repo-root",
        str(Path.cwd()),
        "--decomposition-report",
        str(report_path),
        "--output",
        str(output_path),
    ])

    output = capsys.readouterr().out
    payload = json.loads(output_path.read_text())
    assert '"valid": true' in output
    assert payload["row_count"] == 2


def test_tomography_atlas_package_cli_writes_and_validates(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    report_path = tmp_path / "decomposition.json"
    output_dir = tmp_path / "atlas_package"
    report_path.write_text(json.dumps(sample_decomposition_report(), indent=2, sort_keys=True) + "\n")

    package_main([
        "--repo-root",
        str(Path.cwd()),
        "--decomposition-report",
        str(report_path),
        "--output-dir",
        str(output_dir),
    ])
    validate_main(["--report-dir", str(output_dir)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert (output_dir / "tomography_atlas.json").exists()
    assert (output_dir / "tomography_atlas.md").exists()
