from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, write_json
from neural_geometry.cyclic_tomography_atlas import PROHIBITED_RENDERED_SUBSTRINGS, format_float
from neural_geometry.cyclic_tomology_layer_profile import numeric
from neural_geometry.cyclic_tomology_pattern_catalog import (
    TOMOLOGY_PATTERN_CATALOG_CLAIM_CLASSIFICATION,
    TOMOLOGY_PATTERN_CATALOG_SCHEMA_VERSION,
)
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


TOMOLOGY_TRANSITION_MATRIX_SCHEMA_VERSION = "sno.cyclic_tomology_transition_matrix.v0"
TOMOLOGY_TRANSITION_MATRIX_EVIDENCE_CLASS = "STRUCTURAL_ABSTRACTION_TOMOLOGY_TRANSITION_MATRIX_DIAGNOSTIC"
TOMOLOGY_TRANSITION_MATRIX_CLAIM_CLASSIFICATION = "diagnostic_not_benchmark_claim"
TOMOLOGY_TRANSITION_MATRIX_VALIDATION_SCHEMA_VERSION = "sno.cyclic_tomology_transition_matrix_validation.v0"
TOMOLOGY_TRANSITION_MATRIX_VALIDATION_EVIDENCE_CLASS = "STRUCTURAL_ABSTRACTION_TOMOLOGY_TRANSITION_MATRIX_VALIDATION"
TOMOLOGY_TRANSITION_MATRIX_VALIDATION_CLAIM_CLASSIFICATION = "diagnostic_validation_not_benchmark_claim"

DEFAULT_MODEL_ORDER = ["pythia70m", "pythia160m", "pythia410m", "pythia1b", "pythia1_4b", "pythia2_8b", "pythia6_9b", "pythia12b"]
PHASE_R2_DELTA_THRESHOLD = 0.20


def model_rank(model_key: str, model_order: list[str]) -> tuple[int, str]:
    try:
        return model_order.index(model_key), model_key
    except ValueError:
        return len(model_order), model_key


def group_by_prompt(catalog: dict[str, Any]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for item in catalog.get("profile_patterns", []):
        if isinstance(item, dict) and item.get("prompt_set_id") and item.get("model_key"):
            grouped.setdefault(str(item["prompt_set_id"]), []).append(item)
    return grouped


def transition_pairs(sequence: list[str]) -> list[dict[str, Any]]:
    pairs: list[dict[str, Any]] = []
    for left, right in zip(sequence, sequence[1:], strict=False):
        pairs.append({"from": left, "to": right, "edge": f"{left}->{right}", "changed": left != right})
    return pairs


def count_values(values: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def entropy(values: list[str]) -> float:
    if not values:
        return 0.0
    total = len(values)
    return -sum((count / total) * math.log2(count / total) for count in count_values(values).values())


def max_stable_run(values: list[str]) -> int:
    if not values:
        return 0
    best = 1
    current = 1
    for left, right in zip(values, values[1:], strict=False):
        if left == right:
            current += 1
        else:
            best = max(best, current)
            current = 1
    return max(best, current)


def first_model_with_pattern(rows: list[dict[str, Any]], pattern_id: str) -> str | None:
    for row in rows:
        if row.get("primary_pattern") == pattern_id:
            return str(row.get("model_key"))
        raw_assigned = row.get("assigned_patterns")
        assigned = raw_assigned if isinstance(raw_assigned, list) else []
        if any(isinstance(pattern, dict) and pattern.get("pattern_id") == pattern_id for pattern in assigned):
            return str(row.get("model_key"))
    return None


def best_r2(row: dict[str, Any]) -> float | None:
    raw_best = row.get("best_overall_layer")
    best = raw_best if isinstance(raw_best, dict) else {}
    return numeric(best.get("full_r2"))


def phase_candidates(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    for left, right in zip(rows, rows[1:], strict=False):
        left_r2 = best_r2(left)
        right_r2 = best_r2(right)
        r2_delta = None if left_r2 is None or right_r2 is None else right_r2 - left_r2
        pattern_changed = left.get("primary_pattern") != right.get("primary_pattern")
        frame_changed = left.get("last_dominant_frame") != right.get("last_dominant_frame")
        large_r2_jump = r2_delta is not None and abs(r2_delta) >= PHASE_R2_DELTA_THRESHOLD
        if pattern_changed or frame_changed or large_r2_jump:
            candidates.append(
                {
                    "from_model_key": left.get("model_key"),
                    "to_model_key": right.get("model_key"),
                    "from_primary_pattern": left.get("primary_pattern"),
                    "to_primary_pattern": right.get("primary_pattern"),
                    "from_last_dominant_frame": left.get("last_dominant_frame"),
                    "to_last_dominant_frame": right.get("last_dominant_frame"),
                    "best_r2_delta": r2_delta,
                    "reasons": [
                        reason
                        for reason, include in [
                            ("primary_pattern_changed", pattern_changed),
                            ("last_dominant_frame_changed", frame_changed),
                            ("large_best_r2_delta", large_r2_jump),
                        ]
                        if include
                    ],
                }
            )
    return candidates


def prompt_sequence(prompt_set_id: str, rows: list[dict[str, Any]], model_order: list[str]) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda row: model_rank(str(row.get("model_key")), model_order))
    pattern_sequence = [str(row.get("primary_pattern")) for row in ordered]
    frame_sequence = [str(row.get("last_dominant_frame")) for row in ordered]
    transitions = transition_pairs(pattern_sequence)
    changed_count = sum(1 for transition in transitions if transition["changed"])
    return {
        "prompt_set_id": prompt_set_id,
        "concept_family": ordered[0].get("concept_family") if ordered else None,
        "ground_truth_topology": ordered[0].get("ground_truth_topology") if ordered else None,
        "model_count": len(ordered),
        "model_sequence": [str(row.get("model_key")) for row in ordered],
        "primary_pattern_sequence": pattern_sequence,
        "last_dominant_frame_sequence": frame_sequence,
        "transition_edges": transitions,
        "transition_count": len(transitions),
        "changed_transition_count": changed_count,
        "scale_volatility_score": changed_count / len(transitions) if transitions else 0.0,
        "pattern_entropy": entropy(pattern_sequence),
        "max_stable_run_length": max_stable_run(pattern_sequence),
        "identity_capture_onset_model": first_model_with_pattern(ordered, "identity_capture"),
        "cycle_to_line_onset_model": first_model_with_pattern(ordered, "cycle_to_line_flattening"),
        "line_to_cycle_onset_model": first_model_with_pattern(ordered, "line_to_cycle_closure"),
        "phase_transition_candidates": phase_candidates(ordered),
    }


def transition_counts(sequences: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for sequence in sequences:
        for transition in sequence.get("transition_edges", []):
            edge = str(transition.get("edge"))
            counts[edge] = counts.get(edge, 0) + 1
    return dict(sorted(counts.items()))


def build_transition_matrix(catalog: dict[str, Any], *, model_order: list[str] | None = None) -> dict[str, Any]:
    order = model_order or DEFAULT_MODEL_ORDER
    sequences = [prompt_sequence(prompt_set_id, rows, order) for prompt_set_id, rows in sorted(group_by_prompt(catalog).items())]
    volatile = [sequence for sequence in sequences if numeric(sequence.get("scale_volatility_score")) and sequence["scale_volatility_score"] >= 0.5]
    stable = [sequence for sequence in sequences if sequence.get("changed_transition_count") == 0]
    return {
        "schema_version": TOMOLOGY_TRANSITION_MATRIX_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": TOMOLOGY_TRANSITION_MATRIX_EVIDENCE_CLASS,
        "claim_classification": TOMOLOGY_TRANSITION_MATRIX_CLAIM_CLASSIFICATION,
        "diagnostic_name": "structural_abstraction_tomology_transition_matrix",
        "source_pattern_catalog_schema_version": catalog.get("schema_version"),
        "source_pattern_catalog_claim_classification": catalog.get("claim_classification"),
        "model_order": order,
        "prompt_set_count": len(sequences),
        "global_transition_counts": transition_counts(sequences),
        "stable_prompt_set_count": len(stable),
        "volatile_prompt_set_count": len(volatile),
        "prompt_sequences": sequences,
        "limitations": [
            "metadata-only pattern-transition diagnostic over tomology pattern catalog scalar rows; not benchmark evidence",
            "transition labels summarize rule-based diagnostic annotations across declared model order, not learned dynamics or causal phase transitions",
            "uses existing pattern-catalog rows and does not recompute activations, distances, gates, or model outputs",
            "does not render raw distance matrices, prompt text, logits, activations, hidden states, top-token rows, tensors, metric arrays, W&B internals, or model weights",
            "does not validate SNO, H1, H2, topology recovery, behavior alignment, intervention readiness, or production readiness",
        ],
    }


def render_markdown(matrix: dict[str, Any]) -> str:
    lines = [
        "# Structural Abstraction Tomology Transition Matrix",
        "",
        "## Claim Classification",
        "",
        f"`{matrix['claim_classification']}`",
        "",
        "## Evidence Class",
        "",
        f"`{matrix['evidence_class']}`",
        "",
        "## Summary",
        "",
        f"- Prompt sets: `{matrix['prompt_set_count']}`",
        f"- Stable prompt sets: `{matrix['stable_prompt_set_count']}`",
        f"- Volatile prompt sets: `{matrix['volatile_prompt_set_count']}`",
        f"- Global transition counts: `{json.dumps(matrix['global_transition_counts'], sort_keys=True)}`",
        "- Raw payload content rendered: `false`",
        "",
        "## Prompt Sequences",
        "",
        "| Prompt Set | Models | Pattern Sequence | Volatility | Entropy | Max Stable Run | Identity Onset | Cycle→Line Onset | Line→Cycle Onset | Phase Candidates |",
        "| --- | ---: | --- | ---: | ---: | ---: | --- | --- | --- | ---: |",
    ]
    for sequence in matrix.get("prompt_sequences", []):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(sequence.get("prompt_set_id", "")),
                    str(sequence.get("model_count", "")),
                    " → ".join(sequence.get("primary_pattern_sequence", [])),
                    format_float(sequence.get("scale_volatility_score")),
                    format_float(sequence.get("pattern_entropy")),
                    str(sequence.get("max_stable_run_length", "")),
                    str(sequence.get("identity_capture_onset_model") or ""),
                    str(sequence.get("cycle_to_line_onset_model") or ""),
                    str(sequence.get("line_to_cycle_onset_model") or ""),
                    str(len(sequence.get("phase_transition_candidates", []))),
                ]
            )
            + " |"
        )
    lines.extend(["", "## Limitations", ""])
    lines.extend([f"- {limitation}" for limitation in matrix["limitations"]])
    lines.append("")
    return "\n".join(lines)


def write_matrix_package(matrix: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "tomology_transition_matrix.json"
    markdown_path = output_dir / "tomology_transition_matrix.md"
    write_json(json_path, matrix)
    markdown_path.write_text(render_markdown(matrix))
    return {"json": str(json_path), "markdown": str(markdown_path)}


def load_matrix_package(report_dir: Path) -> tuple[dict[str, Any], str]:
    json_path = report_dir / "tomology_transition_matrix.json"
    markdown_path = report_dir / "tomology_transition_matrix.md"
    if not json_path.exists():
        raise ValueError(f"missing tomology_transition_matrix.json in {report_dir}")
    if not markdown_path.exists():
        raise ValueError(f"missing tomology_transition_matrix.md in {report_dir}")
    return load_json(json_path), markdown_path.read_text()


def validate_matrix_package(report_dir: Path) -> dict[str, Any]:
    matrix, markdown = load_matrix_package(report_dir)
    errors: list[str] = []
    if matrix.get("schema_version") != TOMOLOGY_TRANSITION_MATRIX_SCHEMA_VERSION:
        errors.append("invalid_matrix_schema_version")
    if matrix.get("evidence_class") != TOMOLOGY_TRANSITION_MATRIX_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if matrix.get("claim_classification") != TOMOLOGY_TRANSITION_MATRIX_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if matrix.get("source_pattern_catalog_schema_version") != TOMOLOGY_PATTERN_CATALOG_SCHEMA_VERSION:
        errors.append("invalid_source_pattern_catalog_schema_version")
    if matrix.get("source_pattern_catalog_claim_classification") != TOMOLOGY_PATTERN_CATALOG_CLAIM_CLASSIFICATION:
        errors.append("invalid_source_pattern_catalog_claim_classification")
    if matrix.get("prompt_set_count") != len(matrix.get("prompt_sequences", [])):
        errors.append("prompt_set_count_mismatch")
    if not matrix.get("prompt_sequences"):
        errors.append("missing_prompt_sequences")
    required_markdown = [
        "# Structural Abstraction Tomology Transition Matrix",
        "## Claim Classification",
        "## Evidence Class",
        "## Summary",
        "## Prompt Sequences",
        "## Limitations",
    ]
    if any(text not in markdown for text in required_markdown):
        errors.append("missing_required_markdown_sections")
    combined = f"{json.dumps(matrix, sort_keys=True).lower()}\n{markdown.lower()}"
    prohibited = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited:
        errors.append("prohibited_raw_or_claim_text_present")
    return {
        "schema_version": TOMOLOGY_TRANSITION_MATRIX_VALIDATION_SCHEMA_VERSION,
        "evidence_class": TOMOLOGY_TRANSITION_MATRIX_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": TOMOLOGY_TRANSITION_MATRIX_VALIDATION_CLAIM_CLASSIFICATION,
        "report_dir": str(report_dir),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "prompt_set_count": matrix.get("prompt_set_count"),
        "prohibited_substrings_present": prohibited,
        "limitations": [
            "transition-matrix package validation checks metadata package completeness and obvious raw-payload leak markers only",
            "does not validate SNO, H1, H2, topology recovery, behavior alignment, intervention readiness, or production readiness",
        ],
    }


def run_matrix(args: argparse.Namespace) -> Path:
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    matrix = build_transition_matrix(load_json(Path(args.pattern_catalog).resolve()))
    write_json(output, matrix)
    print(json.dumps({"matrix": str(output), "prompt_set_count": matrix["prompt_set_count"], "valid": True}, indent=2, sort_keys=True))
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a metadata-only structural abstraction tomology transition matrix from a pattern catalog.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--pattern-catalog", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    run_matrix(build_parser().parse_args(argv))


def package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a metadata-only structural abstraction tomology transition-matrix package.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--pattern-catalog", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    assert_path_outside_repo(output_dir, repo_root)
    paths = write_matrix_package(build_transition_matrix(load_json(Path(args.pattern_catalog).resolve())), output_dir)
    validation = validate_matrix_package(output_dir)
    print(json.dumps({"paths": paths, "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only structural abstraction tomology transition-matrix package.")
    parser.add_argument("--report-dir", required=True, type=Path)
    validation = validate_matrix_package(Path(parser.parse_args(argv).report_dir).resolve())
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
