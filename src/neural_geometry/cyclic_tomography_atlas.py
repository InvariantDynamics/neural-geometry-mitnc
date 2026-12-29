from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


TOMOGRAPHY_ATLAS_SCHEMA_VERSION = "sno.cyclic_structural_abstraction_tomography_atlas.v0"
TOMOGRAPHY_ATLAS_EVIDENCE_CLASS = "STRUCTURAL_ABSTRACTION_TOMOGRAPHY_ATLAS_DIAGNOSTIC"
TOMOGRAPHY_ATLAS_CLAIM_CLASSIFICATION = "diagnostic_not_benchmark_claim"
TOMOGRAPHY_ATLAS_VALIDATION_SCHEMA_VERSION = "sno.cyclic_structural_abstraction_tomography_atlas_validation.v0"
TOMOGRAPHY_ATLAS_VALIDATION_EVIDENCE_CLASS = "STRUCTURAL_ABSTRACTION_TOMOGRAPHY_ATLAS_VALIDATION"
TOMOGRAPHY_ATLAS_VALIDATION_CLAIM_CLASSIFICATION = "diagnostic_validation_not_benchmark_claim"

PROHIBITED_RENDERED_SUBSTRINGS = [
    "cosine_distance_matrix",
    "euclidean_distance_matrix",
    "prompt_text",
    "top_tokens",
    "source_final_token",
    "raw_logits",
    "hidden_states",
    "model_output",
    ".safetensors",
    ".jsonl",
    "validated sno",
    "proves topology recovery",
    "steering safe",
    "production ready",
]


def model_key_for_report(report: dict[str, Any]) -> str:
    model_ref = report.get("model_ref")
    if isinstance(model_ref, dict) and model_ref.get("model_key"):
        return str(model_ref["model_key"])
    return "unknown_model"


def family_rows(report: dict[str, Any], *, source_path: Path) -> list[dict[str, Any]]:
    model_key = model_key_for_report(report)
    benchmark_id = str(report.get("benchmark_id", "unknown_benchmark"))
    rows: list[dict[str, Any]] = []
    for family in report.get("families", []):
        if not isinstance(family, dict):
            continue
        prompt_set_id = str(family.get("prompt_set_id"))
        for decomposition in family.get("layer_metric_decompositions", []):
            if not isinstance(decomposition, dict):
                continue
            shares = decomposition.get("contribution_shares")
            shares = shares if isinstance(shares, dict) else {}
            rows.append(
                {
                    "model_key": model_key,
                    "benchmark_id": benchmark_id,
                    "prompt_set_id": prompt_set_id,
                    "concept_family": family.get("concept_family"),
                    "ground_truth_topology": family.get("ground_truth_topology"),
                    "layer_index": decomposition.get("layer_index"),
                    "metric": decomposition.get("metric"),
                    "dominant_frame": decomposition.get("best_single_frame"),
                    "dominant_frame_r2": decomposition.get("best_single_frame_r2"),
                    "full_r2": decomposition.get("full_r2"),
                    "cross_validated_r2": decomposition.get("cross_validated_r2"),
                    "cycle_delta_r2_after_identity_and_line": decomposition.get("cycle_delta_r2_after_identity_and_line"),
                    "cycle_share": shares.get("cycle_distance"),
                    "line_share": shares.get("line_distance"),
                    "identity_share": shares.get("identity_control_geometry"),
                    "shared_collinear_explained_share": shares.get("shared_collinear_explained"),
                    "unexplained_residual_share": shares.get("unexplained_residual"),
                    "source_report": source_path.name,
                }
            )
    return sorted(rows, key=lambda row: (str(row["model_key"]), str(row["prompt_set_id"]), int(row["layer_index"]), str(row["metric"])))


def best_rows_by_family(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault((str(row["model_key"]), str(row["prompt_set_id"])), []).append(row)
    return [max(items, key=lambda item: float(item.get("full_r2") or 0.0)) for _, items in sorted(grouped.items())]


def count_values(rows: list[dict[str, Any]], key: str) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        value = str(row.get(key))
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def build_tomography_atlas(reports: list[tuple[Path, dict[str, Any]]]) -> dict[str, Any]:
    rows = [row for path, report in reports for row in family_rows(report, source_path=path)]
    best_rows = best_rows_by_family(rows)
    return {
        "schema_version": TOMOGRAPHY_ATLAS_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": TOMOGRAPHY_ATLAS_EVIDENCE_CLASS,
        "claim_classification": TOMOGRAPHY_ATLAS_CLAIM_CLASSIFICATION,
        "diagnostic_name": "structural_abstraction_tomography_atlas",
        "source_report_count": len(reports),
        "row_count": len(rows),
        "best_family_row_count": len(best_rows),
        "model_keys": sorted({str(row["model_key"]) for row in rows}),
        "dominant_frame_counts_all_rows": count_values(rows, "dominant_frame"),
        "dominant_frame_counts_best_rows": count_values(best_rows, "dominant_frame"),
        "best_family_rows": best_rows,
        "rows": rows,
        "limitations": [
            "metadata-only atlas over structural-abstraction tomography diagnostics; not benchmark evidence",
            "aggregates scalar observer-frame decomposition fields and does not recompute activations, distances, gates, or model outputs",
            "dominant frames and delta-r2 values report compatibility with tested candidate frames, not causal mechanism proof",
            "does not render raw distance matrices, prompt text, logits, activations, hidden states, top-token rows, tensors, metric arrays, W&B internals, or model weights",
            "does not validate SNO, H1, H2, topology recovery, behavior alignment, intervention readiness, or production readiness",
        ],
    }


def format_float(value: Any) -> str:
    if isinstance(value, int | float) and not isinstance(value, bool):
        return f"{value:.6f}"
    return ""


def render_markdown(atlas: dict[str, Any]) -> str:
    lines = [
        "# Structural Abstraction Tomography Atlas",
        "",
        "## Claim Classification",
        "",
        f"`{atlas['claim_classification']}`",
        "",
        "## Evidence Class",
        "",
        f"`{atlas['evidence_class']}`",
        "",
        "## Summary",
        "",
        f"- Source reports: `{atlas['source_report_count']}`",
        f"- Rows: `{atlas['row_count']}`",
        f"- Best family rows: `{atlas['best_family_row_count']}`",
        f"- Model keys: `{', '.join(atlas['model_keys'])}`",
        "- Raw payload content rendered: `false`",
        "",
        "## Best Family Rows",
        "",
        "| Model | Prompt Set | Layer | Metric | Dominant Frame | Full R2 | CV R2 | Cycle Delta | Identity Share | Line Share | Cycle Share | Unexplained |",
        "| --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in atlas.get("best_family_rows", []):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.get("model_key", "")),
                    str(row.get("prompt_set_id", "")),
                    str(row.get("layer_index", "")),
                    str(row.get("metric", "")),
                    str(row.get("dominant_frame", "")),
                    format_float(row.get("full_r2")),
                    format_float(row.get("cross_validated_r2")),
                    format_float(row.get("cycle_delta_r2_after_identity_and_line")),
                    format_float(row.get("identity_share")),
                    format_float(row.get("line_share")),
                    format_float(row.get("cycle_share")),
                    format_float(row.get("unexplained_residual_share")),
                ]
            )
            + " |"
        )
    lines.extend(["", "## Limitations", ""])
    lines.extend([f"- {limitation}" for limitation in atlas["limitations"]])
    lines.append("")
    return "\n".join(lines)


def write_atlas_package(atlas: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "tomography_atlas.json"
    markdown_path = output_dir / "tomography_atlas.md"
    write_json(json_path, atlas)
    markdown_path.write_text(render_markdown(atlas))
    return {"json": str(json_path), "markdown": str(markdown_path)}


def load_atlas_package(report_dir: Path) -> tuple[dict[str, Any], str]:
    json_path = report_dir / "tomography_atlas.json"
    markdown_path = report_dir / "tomography_atlas.md"
    if not json_path.exists():
        raise ValueError(f"missing tomography_atlas.json in {report_dir}")
    if not markdown_path.exists():
        raise ValueError(f"missing tomography_atlas.md in {report_dir}")
    return load_json(json_path), markdown_path.read_text()


def validate_atlas_package(report_dir: Path) -> dict[str, Any]:
    atlas, markdown = load_atlas_package(report_dir)
    errors: list[str] = []
    if atlas.get("schema_version") != TOMOGRAPHY_ATLAS_SCHEMA_VERSION:
        errors.append("invalid_atlas_schema_version")
    if atlas.get("evidence_class") != TOMOGRAPHY_ATLAS_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if atlas.get("claim_classification") != TOMOGRAPHY_ATLAS_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if not atlas.get("best_family_rows"):
        errors.append("missing_best_family_rows")
    if atlas.get("best_family_row_count") != len(atlas.get("best_family_rows", [])):
        errors.append("best_family_row_count_mismatch")
    if atlas.get("row_count") != len(atlas.get("rows", [])):
        errors.append("row_count_mismatch")
    required_markdown = [
        "# Structural Abstraction Tomography Atlas",
        "## Claim Classification",
        "## Evidence Class",
        "## Summary",
        "## Best Family Rows",
        "## Limitations",
    ]
    if any(text not in markdown for text in required_markdown):
        errors.append("missing_required_markdown_sections")
    serialized_atlas = json.dumps(atlas, sort_keys=True).lower()
    lower_markdown = markdown.lower()
    combined_rendered_content = f"{serialized_atlas}\n{lower_markdown}"
    prohibited_present = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined_rendered_content]
    if prohibited_present:
        errors.append("prohibited_raw_or_claim_text_present")
    return {
        "schema_version": TOMOGRAPHY_ATLAS_VALIDATION_SCHEMA_VERSION,
        "evidence_class": TOMOGRAPHY_ATLAS_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": TOMOGRAPHY_ATLAS_VALIDATION_CLAIM_CLASSIFICATION,
        "report_dir": str(report_dir),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "row_count": atlas.get("row_count"),
        "prohibited_substrings_present": prohibited_present,
        "limitations": [
            "atlas package validation checks metadata package completeness and obvious raw-payload leak markers only",
            "does not validate SNO, H1, H2, topology recovery, behavior alignment, intervention readiness, or production readiness",
        ],
    }


def run_atlas(args: argparse.Namespace) -> Path:
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    reports = [(Path(path).resolve(), load_json(Path(path).resolve())) for path in args.decomposition_report]
    atlas = build_tomography_atlas(reports)
    write_json(output, atlas)
    print(json.dumps({"atlas": str(output), "row_count": atlas["row_count"], "valid": True}, indent=2, sort_keys=True))
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a metadata-only structural abstraction tomography atlas from decomposition diagnostics.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--decomposition-report", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    run_atlas(build_parser().parse_args(argv))


def package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a metadata-only structural abstraction tomography atlas package.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--decomposition-report", action="append", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    assert_path_outside_repo(output_dir, repo_root)
    reports = [(Path(path).resolve(), load_json(Path(path).resolve())) for path in args.decomposition_report]
    paths = write_atlas_package(build_tomography_atlas(reports), output_dir)
    validation = validate_atlas_package(output_dir)
    print(json.dumps({"paths": paths, "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only structural abstraction tomography atlas package.")
    parser.add_argument("--report-dir", required=True, type=Path)
    validation = validate_atlas_package(Path(parser.parse_args(argv).report_dir).resolve())
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
