from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS, format_float
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


TOMOLOGY_LAYER_PROFILE_SCHEMA_VERSION = "sno.cyclic_tomology_layer_profile.v0"
TOMOLOGY_LAYER_PROFILE_EVIDENCE_CLASS = "STRUCTURAL_ABSTRACTION_TOMOLOGY_LAYER_PROFILE_DIAGNOSTIC"
TOMOLOGY_LAYER_PROFILE_CLAIM_CLASSIFICATION = "diagnostic_not_benchmark_claim"
TOMOLOGY_LAYER_PROFILE_VALIDATION_SCHEMA_VERSION = "sno.cyclic_tomology_layer_profile_validation.v0"
TOMOLOGY_LAYER_PROFILE_VALIDATION_EVIDENCE_CLASS = "STRUCTURAL_ABSTRACTION_TOMOLOGY_LAYER_PROFILE_VALIDATION"
TOMOLOGY_LAYER_PROFILE_VALIDATION_CLAIM_CLASSIFICATION = "diagnostic_validation_not_benchmark_claim"

FRAME_SHARE_KEYS = {
    "cycle_distance": "cycle_share",
    "line_distance": "line_share",
    "identity_control_geometry": "identity_share",
    "unexplained_residual": "unexplained_residual_share",
    "shared_collinear_explained": "shared_collinear_explained_share",
}


def numeric(value: Any) -> float | None:
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    return None


def compact_layer_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "layer_index": row.get("layer_index"),
        "metric": row.get("metric"),
        "dominant_frame": row.get("dominant_frame"),
        "full_r2": row.get("full_r2"),
        "cross_validated_r2": row.get("cross_validated_r2"),
        "cycle_delta_r2_after_identity_and_line": row.get("cycle_delta_r2_after_identity_and_line"),
        "cycle_share": row.get("cycle_share"),
        "line_share": row.get("line_share"),
        "identity_share": row.get("identity_share"),
        "shared_collinear_explained_share": row.get("shared_collinear_explained_share"),
        "unexplained_residual_share": row.get("unexplained_residual_share"),
    }


def best_row(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    def score(row: dict[str, Any]) -> float:
        value = numeric(row.get(key))
        return value if value is not None else float("-inf")

    return max(rows, key=score)


def layer_profiles_for_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        layer_index = row.get("layer_index")
        if isinstance(layer_index, int):
            grouped.setdefault(layer_index, []).append(row)
    return [compact_layer_row(best_row(layer_rows, "full_r2")) for _, layer_rows in sorted(grouped.items())]


def frame_best_layers(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any] | None]:
    best: dict[str, dict[str, Any] | None] = {}
    for frame_id, share_key in FRAME_SHARE_KEYS.items():
        candidates = [row for row in rows if numeric(row.get(share_key)) is not None]
        best[frame_id] = compact_layer_row(best_row(candidates, share_key)) if candidates else None
    return best


def delta(last: dict[str, Any], first: dict[str, Any], key: str) -> float | None:
    left = numeric(last.get(key))
    right = numeric(first.get(key))
    if left is None or right is None:
        return None
    return left - right


def emergence_summary(layer_profiles: list[dict[str, Any]]) -> dict[str, Any]:
    if not layer_profiles:
        return {}
    first = layer_profiles[0]
    last = layer_profiles[-1]
    return {
        "first_layer_index": first.get("layer_index"),
        "last_layer_index": last.get("layer_index"),
        "first_dominant_frame": first.get("dominant_frame"),
        "last_dominant_frame": last.get("dominant_frame"),
        "dominant_frame_changed": first.get("dominant_frame") != last.get("dominant_frame"),
        "full_r2_delta_last_minus_first": delta(last, first, "full_r2"),
        "cycle_share_delta_last_minus_first": delta(last, first, "cycle_share"),
        "line_share_delta_last_minus_first": delta(last, first, "line_share"),
        "identity_share_delta_last_minus_first": delta(last, first, "identity_share"),
        "shared_collinear_explained_delta_last_minus_first": delta(last, first, "shared_collinear_explained_share"),
        "unexplained_residual_delta_last_minus_first": delta(last, first, "unexplained_residual_share"),
    }


def profile_for_group(model_key: str, prompt_set_id: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    profiles = layer_profiles_for_rows(rows)
    best = compact_layer_row(best_row(rows, "full_r2"))
    return {
        "model_key": model_key,
        "prompt_set_id": prompt_set_id,
        "concept_family": rows[0].get("concept_family"),
        "ground_truth_topology": rows[0].get("ground_truth_topology"),
        "layer_count": len(profiles),
        "metric_row_count": len(rows),
        "best_overall_layer": best,
        "layer_profiles": profiles,
        "frame_best_layers": frame_best_layers(rows),
        "emergence_summary": emergence_summary(profiles),
    }


def build_layer_profile(atlas: dict[str, Any]) -> dict[str, Any]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in atlas.get("rows", []):
        if isinstance(row, dict) and row.get("model_key") and row.get("prompt_set_id"):
            grouped.setdefault((str(row["model_key"]), str(row["prompt_set_id"])), []).append(row)
    profiles = [profile_for_group(model, prompt_set, rows) for (model, prompt_set), rows in sorted(grouped.items())]
    changed_count = sum(1 for profile in profiles if profile.get("emergence_summary", {}).get("dominant_frame_changed") is True)
    return {
        "schema_version": TOMOLOGY_LAYER_PROFILE_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": TOMOLOGY_LAYER_PROFILE_EVIDENCE_CLASS,
        "claim_classification": TOMOLOGY_LAYER_PROFILE_CLAIM_CLASSIFICATION,
        "diagnostic_name": "structural_abstraction_tomology_layer_profile",
        "source_atlas_schema_version": atlas.get("schema_version"),
        "source_atlas_claim_classification": atlas.get("claim_classification"),
        "profile_count": len(profiles),
        "dominant_frame_changed_profile_count": changed_count,
        "model_keys": sorted({str(profile["model_key"]) for profile in profiles}),
        "prompt_set_ids": sorted({str(profile["prompt_set_id"]) for profile in profiles}),
        "profiles": profiles,
        "limitations": [
            "metadata-only layer-profile diagnostic over tomography atlas scalar rows; not benchmark evidence",
            "uses existing atlas decomposition rows and does not recompute activations, distances, gates, or model outputs",
            "layer profiles report observer-frame compatibility trajectories, not causal mechanism proof",
            "does not render raw distance matrices, prompt text, logits, activations, hidden states, top-token rows, tensors, metric arrays, W&B internals, or model weights",
            "does not validate SNO, H1, H2, topology recovery, behavior alignment, intervention readiness, or production readiness",
        ],
    }


def render_markdown(profile: dict[str, Any]) -> str:
    lines = [
        "# Structural Abstraction Tomology Layer Profile",
        "",
        "## Claim Classification",
        "",
        f"`{profile['claim_classification']}`",
        "",
        "## Evidence Class",
        "",
        f"`{profile['evidence_class']}`",
        "",
        "## Summary",
        "",
        f"- Profiles: `{profile['profile_count']}`",
        f"- Dominant-frame changes: `{profile['dominant_frame_changed_profile_count']}`",
        f"- Model keys: `{', '.join(profile['model_keys'])}`",
        "- Raw payload content rendered: `false`",
        "",
        "## Profile Rows",
        "",
        "| Model | Prompt Set | Layers | First Frame | Last Frame | Changed | Best Layer | Best Metric | Best Frame | Best R2 | Cycle Δ | Line Δ | Identity Δ | Shared Δ |",
        "| --- | --- | ---: | --- | --- | --- | ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for item in profile.get("profiles", []):
        summary = item.get("emergence_summary", {})
        best = item.get("best_overall_layer", {})
        lines.append(
            "| "
            + " | ".join(
                [
                    str(item.get("model_key", "")),
                    str(item.get("prompt_set_id", "")),
                    str(item.get("layer_count", "")),
                    str(summary.get("first_dominant_frame", "")),
                    str(summary.get("last_dominant_frame", "")),
                    str(summary.get("dominant_frame_changed", "")).lower(),
                    str(best.get("layer_index", "")),
                    str(best.get("metric", "")),
                    str(best.get("dominant_frame", "")),
                    format_float(best.get("full_r2")),
                    format_float(summary.get("cycle_share_delta_last_minus_first")),
                    format_float(summary.get("line_share_delta_last_minus_first")),
                    format_float(summary.get("identity_share_delta_last_minus_first")),
                    format_float(summary.get("shared_collinear_explained_delta_last_minus_first")),
                ]
            )
            + " |"
        )
    lines.extend(["", "## Limitations", ""])
    lines.extend([f"- {limitation}" for limitation in profile["limitations"]])
    lines.append("")
    return "\n".join(lines)


def write_profile_package(profile: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "tomology_layer_profile.json"
    markdown_path = output_dir / "tomology_layer_profile.md"
    write_json(json_path, profile)
    markdown_path.write_text(render_markdown(profile))
    return {"json": str(json_path), "markdown": str(markdown_path)}


def load_profile_package(report_dir: Path) -> tuple[dict[str, Any], str]:
    json_path = report_dir / "tomology_layer_profile.json"
    markdown_path = report_dir / "tomology_layer_profile.md"
    if not json_path.exists():
        raise ValueError(f"missing tomology_layer_profile.json in {report_dir}")
    if not markdown_path.exists():
        raise ValueError(f"missing tomology_layer_profile.md in {report_dir}")
    return load_json(json_path), markdown_path.read_text()


def validate_profile_package(report_dir: Path) -> dict[str, Any]:
    profile, markdown = load_profile_package(report_dir)
    errors: list[str] = []
    if profile.get("schema_version") != TOMOLOGY_LAYER_PROFILE_SCHEMA_VERSION:
        errors.append("invalid_profile_schema_version")
    if profile.get("evidence_class") != TOMOLOGY_LAYER_PROFILE_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if profile.get("claim_classification") != TOMOLOGY_LAYER_PROFILE_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if profile.get("profile_count") != len(profile.get("profiles", [])):
        errors.append("profile_count_mismatch")
    if not profile.get("profiles"):
        errors.append("missing_profiles")
    required_markdown = [
        "# Structural Abstraction Tomology Layer Profile",
        "## Claim Classification",
        "## Evidence Class",
        "## Summary",
        "## Profile Rows",
        "## Limitations",
    ]
    if any(text not in markdown for text in required_markdown):
        errors.append("missing_required_markdown_sections")
    combined = f"{json.dumps(profile, sort_keys=True).lower()}\n{markdown.lower()}"
    prohibited = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited:
        errors.append("prohibited_raw_or_claim_text_present")
    return {
        "schema_version": TOMOLOGY_LAYER_PROFILE_VALIDATION_SCHEMA_VERSION,
        "evidence_class": TOMOLOGY_LAYER_PROFILE_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": TOMOLOGY_LAYER_PROFILE_VALIDATION_CLAIM_CLASSIFICATION,
        "report_dir": str(report_dir),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "profile_count": profile.get("profile_count"),
        "prohibited_substrings_present": prohibited,
        "limitations": [
            "layer-profile package validation checks metadata package completeness and obvious raw-payload leak markers only",
            "does not validate SNO, H1, H2, topology recovery, behavior alignment, intervention readiness, or production readiness",
        ],
    }


def run_profile(args: argparse.Namespace) -> Path:
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    profile = build_layer_profile(load_json(Path(args.atlas).resolve()))
    write_json(output, profile)
    print(json.dumps({"profile": str(output), "profile_count": profile["profile_count"], "valid": True}, indent=2, sort_keys=True))
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a structural abstraction tomology layer-profile report from a tomography atlas.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--atlas", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    run_profile(build_parser().parse_args(argv))


def package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a metadata-only structural abstraction tomology layer-profile package.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--atlas", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    assert_path_outside_repo(output_dir, repo_root)
    paths = write_profile_package(build_layer_profile(load_json(Path(args.atlas).resolve())), output_dir)
    validation = validate_profile_package(output_dir)
    print(json.dumps({"paths": paths, "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only structural abstraction tomology layer-profile package.")
    parser.add_argument("--report-dir", required=True, type=Path)
    validation = validate_profile_package(Path(parser.parse_args(argv).report_dir).resolve())
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
