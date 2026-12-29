from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS, format_float
from neural_geometry.cyclic_tomology_layer_profile import (
    TOMOLOGY_LAYER_PROFILE_CLAIM_CLASSIFICATION,
    TOMOLOGY_LAYER_PROFILE_SCHEMA_VERSION,
    numeric,
)
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


TOMOLOGY_PATTERN_CATALOG_SCHEMA_VERSION = "sno.cyclic_tomology_pattern_catalog.v0"
TOMOLOGY_PATTERN_CATALOG_EVIDENCE_CLASS = "STRUCTURAL_ABSTRACTION_TOMOLOGY_PATTERN_CATALOG_DIAGNOSTIC"
TOMOLOGY_PATTERN_CATALOG_CLAIM_CLASSIFICATION = "diagnostic_not_benchmark_claim"
TOMOLOGY_PATTERN_CATALOG_VALIDATION_SCHEMA_VERSION = "sno.cyclic_tomology_pattern_catalog_validation.v0"
TOMOLOGY_PATTERN_CATALOG_VALIDATION_EVIDENCE_CLASS = "STRUCTURAL_ABSTRACTION_TOMOLOGY_PATTERN_CATALOG_VALIDATION"
TOMOLOGY_PATTERN_CATALOG_VALIDATION_CLAIM_CLASSIFICATION = "diagnostic_validation_not_benchmark_claim"

DEFAULT_THRESHOLDS = {
    "meaningful_delta": 0.05,
    "identity_capture_share": 0.15,
    "low_margin": 0.03,
}

PATTERN_DEFINITIONS = {
    "stable_frame": "dominant abstraction frame is unchanged across observed layer profile",
    "frame_transition": "dominant abstraction frame changes across observed layer profile",
    "cycle_emergence": "cycle frame becomes dominant or gains meaningful share from first to last observed layer",
    "line_emergence": "line frame becomes dominant or gains meaningful share from first to last observed layer",
    "identity_capture": "identity-control frame dominates late/best layer or reaches a high diagnostic share",
    "cycle_to_line_flattening": "profile shifts from cyclic frame toward line frame over depth",
    "line_to_cycle_closure": "profile shifts from line frame toward cyclic frame over depth",
    "low_margin_competition": "top two candidate-frame shares are close at the best observed layer",
}

SHARE_KEYS_BY_FRAME = {
    "cycle_distance": "cycle_share",
    "line_distance": "line_share",
    "identity_control_geometry": "identity_share",
    "shared_collinear_explained": "shared_collinear_explained_share",
}

PATTERN_PRIORITY = [
    "identity_capture",
    "cycle_to_line_flattening",
    "line_to_cycle_closure",
    "cycle_emergence",
    "line_emergence",
    "frame_transition",
    "low_margin_competition",
    "stable_frame",
]


def profile_layers(profile: dict[str, Any]) -> list[dict[str, Any]]:
    layers = profile.get("layer_profiles")
    return [layer for layer in layers if isinstance(layer, dict)] if isinstance(layers, list) else []


def compressed_dominant_sequence(layers: list[dict[str, Any]]) -> list[dict[str, Any]]:
    sequence: list[dict[str, Any]] = []
    for layer in layers:
        frame = str(layer.get("dominant_frame"))
        layer_index = layer.get("layer_index")
        if sequence and sequence[-1]["dominant_frame"] == frame:
            sequence[-1]["last_layer_index"] = layer_index
            sequence[-1]["layer_count"] += 1
        else:
            sequence.append(
                {
                    "dominant_frame": frame,
                    "first_layer_index": layer_index,
                    "last_layer_index": layer_index,
                    "layer_count": 1,
                }
            )
    return sequence


def frame_shares(layer: dict[str, Any]) -> dict[str, float]:
    shares: dict[str, float] = {}
    for frame, key in SHARE_KEYS_BY_FRAME.items():
        value = numeric(layer.get(key))
        if value is not None:
            shares[frame] = value
    return shares


def share_delta(summary: dict[str, Any], key: str) -> float | None:
    return numeric(summary.get(key))


def top_share_margin(layer: dict[str, Any]) -> float | None:
    values = sorted(frame_shares(layer).values(), reverse=True)
    if len(values) < 2:
        return None
    return values[0] - values[1]


def best_share(profile: dict[str, Any], frame: str, share_key: str) -> float | None:
    row = profile.get("frame_best_layers", {}).get(frame) if isinstance(profile.get("frame_best_layers"), dict) else None
    return numeric(row.get(share_key)) if isinstance(row, dict) else None


def pattern(pattern_id: str, score: float, evidence: dict[str, Any]) -> dict[str, Any]:
    return {
        "pattern_id": pattern_id,
        "score": max(0.0, min(1.0, score)),
        "definition": PATTERN_DEFINITIONS[pattern_id],
        "evidence": evidence,
    }


def classify_profile(profile: dict[str, Any], *, thresholds: dict[str, float] | None = None) -> dict[str, Any]:
    threshold = dict(DEFAULT_THRESHOLDS)
    if thresholds:
        threshold.update(thresholds)
    layers = profile_layers(profile)
    summary = profile.get("emergence_summary", {}) if isinstance(profile.get("emergence_summary"), dict) else {}
    best = profile.get("best_overall_layer", {}) if isinstance(profile.get("best_overall_layer"), dict) else {}
    sequence = compressed_dominant_sequence(layers)
    switch_count = max(0, len(sequence) - 1)
    first_frame = summary.get("first_dominant_frame")
    last_frame = summary.get("last_dominant_frame")
    cycle_delta = share_delta(summary, "cycle_share_delta_last_minus_first")
    line_delta = share_delta(summary, "line_share_delta_last_minus_first")
    identity_delta = share_delta(summary, "identity_share_delta_last_minus_first")
    best_identity_share = best_share(profile, "identity_control_geometry", "identity_share")
    best_layer_margin = top_share_margin(best) if best else None

    assigned: list[dict[str, Any]] = []
    if switch_count == 0:
        assigned.append(
            pattern(
                "stable_frame",
                1.0,
                {"first_dominant_frame": first_frame, "last_dominant_frame": last_frame, "switch_count": switch_count},
            )
        )
    else:
        assigned.append(
            pattern(
                "frame_transition",
                min(1.0, switch_count / max(1, len(layers) - 1)),
                {"dominant_sequence": sequence, "switch_count": switch_count},
            )
        )

    meaningful_delta = threshold["meaningful_delta"]
    if (last_frame == "cycle_distance" and first_frame != "cycle_distance") or (cycle_delta is not None and cycle_delta >= meaningful_delta):
        assigned.append(
            pattern(
                "cycle_emergence",
                1.0 if last_frame == "cycle_distance" else min(1.0, (cycle_delta or 0.0) / max(meaningful_delta, 1e-12)),
                {"last_dominant_frame": last_frame, "cycle_share_delta_last_minus_first": cycle_delta},
            )
        )
    if (last_frame == "line_distance" and first_frame != "line_distance") or (line_delta is not None and line_delta >= meaningful_delta):
        assigned.append(
            pattern(
                "line_emergence",
                1.0 if last_frame == "line_distance" else min(1.0, (line_delta or 0.0) / max(meaningful_delta, 1e-12)),
                {"last_dominant_frame": last_frame, "line_share_delta_last_minus_first": line_delta},
            )
        )
    if (
        last_frame == "identity_control_geometry"
        or best.get("dominant_frame") == "identity_control_geometry"
        or (best_identity_share is not None and best_identity_share >= threshold["identity_capture_share"])
    ):
        assigned.append(
            pattern(
                "identity_capture",
                1.0 if last_frame == "identity_control_geometry" else min(1.0, (best_identity_share or 0.0) / threshold["identity_capture_share"]),
                {
                    "last_dominant_frame": last_frame,
                    "best_overall_dominant_frame": best.get("dominant_frame"),
                    "best_identity_share": best_identity_share,
                    "identity_share_delta_last_minus_first": identity_delta,
                },
            )
        )
    if first_frame == "cycle_distance" and last_frame == "line_distance":
        assigned.append(
            pattern(
                "cycle_to_line_flattening",
                1.0,
                {"cycle_share_delta_last_minus_first": cycle_delta, "line_share_delta_last_minus_first": line_delta},
            )
        )
    if first_frame == "line_distance" and last_frame == "cycle_distance":
        assigned.append(
            pattern(
                "line_to_cycle_closure",
                1.0,
                {"cycle_share_delta_last_minus_first": cycle_delta, "line_share_delta_last_minus_first": line_delta},
            )
        )
    if best_layer_margin is not None and best_layer_margin <= threshold["low_margin"]:
        assigned.append(
            pattern(
                "low_margin_competition",
                1.0 - min(1.0, best_layer_margin / max(threshold["low_margin"], 1e-12)),
                {"best_layer_index": best.get("layer_index"), "best_layer_top_share_margin": best_layer_margin},
            )
        )

    pattern_ids = {item["pattern_id"] for item in assigned}
    primary = next((pattern_id for pattern_id in PATTERN_PRIORITY if pattern_id in pattern_ids), "unclassified")
    return {
        "model_key": profile.get("model_key"),
        "prompt_set_id": profile.get("prompt_set_id"),
        "concept_family": profile.get("concept_family"),
        "ground_truth_topology": profile.get("ground_truth_topology"),
        "layer_count": profile.get("layer_count"),
        "primary_pattern": primary,
        "assigned_patterns": assigned,
        "dominant_sequence": sequence,
        "switch_count": switch_count,
        "first_dominant_frame": first_frame,
        "last_dominant_frame": last_frame,
        "best_overall_layer": best,
        "first_last_deltas": {
            "cycle_share": cycle_delta,
            "line_share": line_delta,
            "identity_share": identity_delta,
            "shared_collinear_explained_share": share_delta(summary, "shared_collinear_explained_delta_last_minus_first"),
            "unexplained_residual_share": share_delta(summary, "unexplained_residual_delta_last_minus_first"),
            "full_r2": share_delta(summary, "full_r2_delta_last_minus_first"),
        },
    }


def count_patterns(items: list[dict[str, Any]], key: str = "primary_pattern") -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        value = str(item.get(key))
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def count_assigned_patterns(items: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for item in items:
        for assigned in item.get("assigned_patterns", []):
            pattern_id = str(assigned.get("pattern_id"))
            counts[pattern_id] = counts.get(pattern_id, 0) + 1
    return dict(sorted(counts.items()))


def build_pattern_catalog(layer_profile: dict[str, Any], *, thresholds: dict[str, float] | None = None) -> dict[str, Any]:
    profiles = layer_profile.get("profiles", [])
    if not isinstance(profiles, list):
        profiles = []
    classifications = [classify_profile(profile, thresholds=thresholds) for profile in profiles if isinstance(profile, dict)]
    return {
        "schema_version": TOMOLOGY_PATTERN_CATALOG_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": TOMOLOGY_PATTERN_CATALOG_EVIDENCE_CLASS,
        "claim_classification": TOMOLOGY_PATTERN_CATALOG_CLAIM_CLASSIFICATION,
        "diagnostic_name": "structural_abstraction_tomology_pattern_catalog",
        "source_layer_profile_schema_version": layer_profile.get("schema_version"),
        "source_layer_profile_claim_classification": layer_profile.get("claim_classification"),
        "thresholds": dict(DEFAULT_THRESHOLDS) if thresholds is None else {**DEFAULT_THRESHOLDS, **thresholds},
        "pattern_definitions": PATTERN_DEFINITIONS,
        "profile_count": len(classifications),
        "primary_pattern_counts": count_patterns(classifications),
        "assigned_pattern_counts": count_assigned_patterns(classifications),
        "model_keys": sorted({str(item["model_key"]) for item in classifications if item.get("model_key")}),
        "prompt_set_ids": sorted({str(item["prompt_set_id"]) for item in classifications if item.get("prompt_set_id")}),
        "profile_patterns": classifications,
        "limitations": [
            "metadata-only rule catalog over tomology layer-profile scalar rows; not benchmark evidence",
            "pattern labels are diagnostic annotations from declared thresholds, not learned classifiers or causal mechanism claims",
            "uses existing layer-profile rows and does not recompute activations, distances, gates, or model outputs",
            "does not render raw distance matrices, prompt text, logits, activations, hidden states, top-token rows, tensors, metric arrays, W&B internals, or model weights",
            "does not validate SNO, H1, H2, topology recovery, behavior alignment, intervention readiness, or production readiness",
        ],
    }


def render_markdown(catalog: dict[str, Any]) -> str:
    lines = [
        "# Structural Abstraction Tomology Pattern Catalog",
        "",
        "## Claim Classification",
        "",
        f"`{catalog['claim_classification']}`",
        "",
        "## Evidence Class",
        "",
        f"`{catalog['evidence_class']}`",
        "",
        "## Summary",
        "",
        f"- Profiles: `{catalog['profile_count']}`",
        f"- Model keys: `{', '.join(catalog['model_keys'])}`",
        f"- Primary pattern counts: `{json.dumps(catalog['primary_pattern_counts'], sort_keys=True)}`",
        "- Raw payload content rendered: `false`",
        "",
        "## Pattern Definitions",
        "",
    ]
    for pattern_id, definition in sorted(catalog["pattern_definitions"].items()):
        lines.append(f"- `{pattern_id}`: {definition}")
    lines.extend(
        [
            "",
            "## Profile Patterns",
            "",
            "| Model | Prompt Set | Primary Pattern | First Frame | Last Frame | Switches | Best Layer | Best Frame | Best R2 | Patterns |",
            "| --- | --- | --- | --- | --- | ---: | ---: | --- | ---: | --- |",
        ]
    )
    for item in catalog.get("profile_patterns", []):
        best = item.get("best_overall_layer", {}) if isinstance(item.get("best_overall_layer"), dict) else {}
        pattern_ids = ", ".join(str(pattern.get("pattern_id")) for pattern in item.get("assigned_patterns", []))
        lines.append(
            "| "
            + " | ".join(
                [
                    str(item.get("model_key", "")),
                    str(item.get("prompt_set_id", "")),
                    str(item.get("primary_pattern", "")),
                    str(item.get("first_dominant_frame", "")),
                    str(item.get("last_dominant_frame", "")),
                    str(item.get("switch_count", "")),
                    str(best.get("layer_index", "")),
                    str(best.get("dominant_frame", "")),
                    format_float(best.get("full_r2")),
                    pattern_ids,
                ]
            )
            + " |"
        )
    lines.extend(["", "## Limitations", ""])
    lines.extend([f"- {limitation}" for limitation in catalog["limitations"]])
    lines.append("")
    return "\n".join(lines)


def write_catalog_package(catalog: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "tomology_pattern_catalog.json"
    markdown_path = output_dir / "tomology_pattern_catalog.md"
    write_json(json_path, catalog)
    markdown_path.write_text(render_markdown(catalog))
    return {"json": str(json_path), "markdown": str(markdown_path)}


def load_catalog_package(report_dir: Path) -> tuple[dict[str, Any], str]:
    json_path = report_dir / "tomology_pattern_catalog.json"
    markdown_path = report_dir / "tomology_pattern_catalog.md"
    if not json_path.exists():
        raise ValueError(f"missing tomology_pattern_catalog.json in {report_dir}")
    if not markdown_path.exists():
        raise ValueError(f"missing tomology_pattern_catalog.md in {report_dir}")
    return load_json(json_path), markdown_path.read_text()


def validate_catalog_package(report_dir: Path) -> dict[str, Any]:
    catalog, markdown = load_catalog_package(report_dir)
    errors: list[str] = []
    if catalog.get("schema_version") != TOMOLOGY_PATTERN_CATALOG_SCHEMA_VERSION:
        errors.append("invalid_catalog_schema_version")
    if catalog.get("evidence_class") != TOMOLOGY_PATTERN_CATALOG_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if catalog.get("claim_classification") != TOMOLOGY_PATTERN_CATALOG_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if catalog.get("source_layer_profile_schema_version") != TOMOLOGY_LAYER_PROFILE_SCHEMA_VERSION:
        errors.append("invalid_source_layer_profile_schema_version")
    if catalog.get("source_layer_profile_claim_classification") != TOMOLOGY_LAYER_PROFILE_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_layer_profile_claim_classification")
    if catalog.get("profile_count") != len(catalog.get("profile_patterns", [])):
        errors.append("profile_count_mismatch")
    if not catalog.get("profile_patterns"):
        errors.append("missing_profile_patterns")
    required_markdown = [
        "# Structural Abstraction Tomology Pattern Catalog",
        "## Claim Classification",
        "## Evidence Class",
        "## Summary",
        "## Pattern Definitions",
        "## Profile Patterns",
        "## Limitations",
    ]
    if any(text not in markdown for text in required_markdown):
        errors.append("missing_required_markdown_sections")
    combined = f"{json.dumps(catalog, sort_keys=True).lower()}\n{markdown.lower()}"
    prohibited = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited:
        errors.append("prohibited_raw_or_claim_text_present")
    return {
        "schema_version": TOMOLOGY_PATTERN_CATALOG_VALIDATION_SCHEMA_VERSION,
        "evidence_class": TOMOLOGY_PATTERN_CATALOG_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": TOMOLOGY_PATTERN_CATALOG_VALIDATION_CLAIM_CLASSIFICATION,
        "report_dir": str(report_dir),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "profile_count": catalog.get("profile_count"),
        "prohibited_substrings_present": prohibited,
        "limitations": [
            "pattern-catalog package validation checks metadata package completeness and obvious raw-payload leak markers only",
            "does not validate SNO, H1, H2, topology recovery, behavior alignment, intervention readiness, or production readiness",
        ],
    }


def run_catalog(args: argparse.Namespace) -> Path:
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    catalog = build_pattern_catalog(load_json(Path(args.layer_profile).resolve()))
    write_json(output, catalog)
    print(json.dumps({"catalog": str(output), "profile_count": catalog["profile_count"], "valid": True}, indent=2, sort_keys=True))
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a metadata-only structural abstraction tomology pattern catalog from a layer profile.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--layer-profile", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    run_catalog(build_parser().parse_args(argv))


def package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a metadata-only structural abstraction tomology pattern-catalog package.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--layer-profile", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    assert_path_outside_repo(output_dir, repo_root)
    paths = write_catalog_package(build_pattern_catalog(load_json(Path(args.layer_profile).resolve())), output_dir)
    validation = validate_catalog_package(output_dir)
    print(json.dumps({"paths": paths, "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only structural abstraction tomology pattern-catalog package.")
    parser.add_argument("--report-dir", required=True, type=Path)
    validation = validate_catalog_package(Path(parser.parse_args(argv).report_dir).resolve())
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
