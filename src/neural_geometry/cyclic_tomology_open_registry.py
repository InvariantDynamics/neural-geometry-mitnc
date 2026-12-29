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
from neural_geometry.cyclic_tomology_pattern_catalog import (
    PATTERN_DEFINITIONS,
    TOMOLOGY_PATTERN_CATALOG_CLAIM_CLASSIFICATION,
    TOMOLOGY_PATTERN_CATALOG_SCHEMA_VERSION,
)
from neural_geometry.cyclic_tomology_transition_matrix import (
    TOMOLOGY_TRANSITION_MATRIX_CLAIM_CLASSIFICATION,
    TOMOLOGY_TRANSITION_MATRIX_SCHEMA_VERSION,
)
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


OPEN_REGISTRY_SCHEMA_VERSION = "sno.cyclic_tomology_open_registry.v0"
OPEN_REGISTRY_EVIDENCE_CLASS = "STRUCTURAL_ABSTRACTION_TOMOLOGY_OPEN_REGISTRY_DIAGNOSTIC"
OPEN_REGISTRY_CLAIM_CLASSIFICATION = "diagnostic_not_benchmark_claim"
OPEN_REGISTRY_VALIDATION_SCHEMA_VERSION = "sno.cyclic_tomology_open_registry_validation.v0"
OPEN_REGISTRY_VALIDATION_EVIDENCE_CLASS = "STRUCTURAL_ABSTRACTION_TOMOLOGY_OPEN_REGISTRY_VALIDATION"
OPEN_REGISTRY_VALIDATION_CLAIM_CLASSIFICATION = "diagnostic_validation_not_benchmark_claim"

OPEN_SET_STATUSES = {
    "known_compatible",
    "mixed_compatible",
    "ambiguous_low_margin",
    "novel_candidate",
    "insufficient_evidence",
}

CLAIM_LEDGER = [
    {
        "claim_type": "implemented_fact",
        "statement": "OSTR stores metadata-only structural signatures and observer-frame compatibility assessments from existing tomology artifacts.",
    },
    {
        "claim_type": "diagnostic_observation",
        "statement": "Compatibility scores summarize current observer-frame matches under declared heuristic rules.",
    },
    {
        "claim_type": "limitation",
        "statement": "Open-set statuses are epistemic annotations, not true latent regimes or causal mechanism claims.",
    },
    {
        "claim_type": "hypothesis",
        "statement": "Novel-candidate signatures may indicate missing observer frames that should be tested with synthetic controls or prompt/metric ablations.",
    },
    {
        "claim_type": "next_experiment",
        "statement": "Use OSTR rows as the substrate for a signature/fidelity dataset before training any MFKAN surrogate observer.",
    },
]


def observer_frame_registry() -> list[dict[str, Any]]:
    frames = []
    for pattern_id, definition in sorted(PATTERN_DEFINITIONS.items()):
        frames.append(
            {
                "frame_id": f"{pattern_id}_v0",
                "source_pattern_id": pattern_id,
                "frame_kind": "candidate_observer_frame",
                "status": "candidate_observer_frame",
                "definition": definition,
                "match_inputs": ["assigned_patterns", "primary_pattern", "dominant_sequence", "transition_features"],
                "limitations": [
                    "diagnostic compatibility frame only",
                    "does not prove latent topology, causal mechanism, or production control validity",
                ],
            }
        )
    frames.append(
        {
            "frame_id": "unmatched_signature_v0",
            "source_pattern_id": "unmatched_signature",
            "frame_kind": "open_set_residual_frame",
            "status": "candidate_observer_frame",
            "definition": "Signature retains substantial ambiguity, volatility, or residual structure not well summarized by current candidate frames.",
            "match_inputs": ["open_set_status", "novelty_reasons", "residual_indicators"],
            "limitations": [
                "novelty candidate marker only",
                "requires controlled follow-up before adding a new observer frame",
            ],
        }
    )
    return frames


def profile_key(model_key: str, prompt_set_id: str) -> str:
    return f"{model_key}__{prompt_set_id}"


def pattern_by_key(catalog: dict[str, Any]) -> dict[str, dict[str, Any]]:
    by_key: dict[str, dict[str, Any]] = {}
    for item in catalog.get("profile_patterns", []):
        if isinstance(item, dict) and item.get("model_key") and item.get("prompt_set_id"):
            by_key[profile_key(str(item["model_key"]), str(item["prompt_set_id"]))] = item
    return by_key


def transition_by_prompt(matrix: dict[str, Any]) -> dict[str, dict[str, Any]]:
    by_prompt: dict[str, dict[str, Any]] = {}
    for item in matrix.get("prompt_sequences", []):
        if isinstance(item, dict) and item.get("prompt_set_id"):
            by_prompt[str(item["prompt_set_id"])] = item
    return by_prompt


def assigned_compatibilities(pattern_row: dict[str, Any]) -> list[dict[str, Any]]:
    compatibilities: list[dict[str, Any]] = []
    raw_assigned = pattern_row.get("assigned_patterns")
    assigned = raw_assigned if isinstance(raw_assigned, list) else []
    for item in assigned:
        if not isinstance(item, dict) or not item.get("pattern_id"):
            continue
        score = numeric(item.get("score"))
        score = 0.0 if score is None else score
        compatibilities.append(
            {
                "frame_id": f"{item['pattern_id']}_v0",
                "source_pattern_id": item.get("pattern_id"),
                "compatibility": score,
                "confidence": confidence_for_score(score),
                "evidence": item.get("evidence", {}),
            }
        )
    return sorted(compatibilities, key=lambda row: (-float(row["compatibility"]), str(row["frame_id"])))


def confidence_for_score(score: float) -> str:
    if score >= 0.75:
        return "medium"
    if score >= 0.4:
        return "low"
    return "very_low"


def residual_indicators(layer_profile: dict[str, Any], pattern_row: dict[str, Any], transition_row: dict[str, Any] | None) -> dict[str, Any]:
    raw_best = layer_profile.get("best_overall_layer")
    best = raw_best if isinstance(raw_best, dict) else {}
    unexplained = numeric(best.get("unexplained_residual_share"))
    raw_assigned = pattern_row.get("assigned_patterns")
    assigned = raw_assigned if isinstance(raw_assigned, list) else []
    low_margin = pattern_row.get("primary_pattern") == "low_margin_competition" or any(
        item.get("pattern_id") == "low_margin_competition"
        for item in assigned
        if isinstance(item, dict)
    )
    volatility = numeric(transition_row.get("scale_volatility_score")) if transition_row else None
    entropy = numeric(transition_row.get("pattern_entropy")) if transition_row else None
    return {
        "best_unexplained_residual_share": unexplained,
        "low_margin_competition_present": bool(low_margin),
        "transition_volatility": volatility,
        "transition_entropy": entropy,
        "phase_candidate_count": len(transition_row.get("phase_transition_candidates", [])) if transition_row else None,
    }


def novelty_reasons(indicators: dict[str, Any], compatibilities: list[dict[str, Any]], layer_count: int | None) -> list[str]:
    reasons: list[str] = []
    top_score = numeric(compatibilities[0].get("compatibility")) if compatibilities else None
    second_score = numeric(compatibilities[1].get("compatibility")) if len(compatibilities) > 1 else None
    if layer_count is not None and layer_count < 2:
        reasons.append("insufficient_layer_profile_depth")
    if indicators.get("low_margin_competition_present"):
        reasons.append("low_margin_competition_present")
    if numeric(indicators.get("transition_volatility")) is not None and float(indicators["transition_volatility"]) >= 0.7:
        reasons.append("high_scale_volatility")
    if numeric(indicators.get("transition_entropy")) is not None and float(indicators["transition_entropy"]) >= 1.5:
        reasons.append("high_pattern_entropy")
    if numeric(indicators.get("best_unexplained_residual_share")) is not None and float(indicators["best_unexplained_residual_share"]) >= 0.5:
        reasons.append("high_unexplained_residual_share")
    if top_score is None or top_score < 0.4:
        reasons.append("weak_current_frame_match")
    if top_score is not None and second_score is not None and abs(top_score - second_score) <= 0.15:
        reasons.append("multiple_close_frame_matches")
    if indicators.get("phase_candidate_count") and indicators["phase_candidate_count"] >= 3:
        reasons.append("multiple_scale_phase_candidates")
    return sorted(set(reasons))


def open_set_status(reasons: list[str], compatibilities: list[dict[str, Any]], layer_count: int | None) -> str:
    if layer_count is not None and layer_count < 2:
        return "insufficient_evidence"
    top_score = numeric(compatibilities[0].get("compatibility")) if compatibilities else None
    if "weak_current_frame_match" in reasons or ("high_scale_volatility" in reasons and "multiple_scale_phase_candidates" in reasons):
        return "novel_candidate"
    if "low_margin_competition_present" in reasons or "multiple_close_frame_matches" in reasons:
        return "ambiguous_low_margin"
    if top_score is not None and top_score >= 0.75 and len(compatibilities) == 1:
        return "known_compatible"
    if top_score is not None and top_score >= 0.4:
        return "mixed_compatible"
    return "novel_candidate"


def structural_signature(layer_profile: dict[str, Any], pattern_row: dict[str, Any], transition_row: dict[str, Any] | None) -> dict[str, Any]:
    raw_summary = layer_profile.get("emergence_summary")
    summary = raw_summary if isinstance(raw_summary, dict) else {}
    raw_best = layer_profile.get("best_overall_layer")
    best = raw_best if isinstance(raw_best, dict) else {}
    return {
        "dominant_sequence": pattern_row.get("dominant_sequence", []),
        "primary_pattern": pattern_row.get("primary_pattern"),
        "first_dominant_frame": pattern_row.get("first_dominant_frame"),
        "last_dominant_frame": pattern_row.get("last_dominant_frame"),
        "frame_share_deltas": pattern_row.get("first_last_deltas", {}),
        "best_layer_index": best.get("layer_index"),
        "best_full_r2": best.get("full_r2"),
        "best_cross_validated_r2": best.get("cross_validated_r2"),
        "best_unexplained_residual_share": best.get("unexplained_residual_share"),
        "layer_count": layer_profile.get("layer_count"),
        "metric_row_count": layer_profile.get("metric_row_count"),
        "profile_first_last_summary": summary,
        "scale_pattern_sequence": transition_row.get("primary_pattern_sequence") if transition_row else None,
        "scale_volatility_score": transition_row.get("scale_volatility_score") if transition_row else None,
        "pattern_entropy": transition_row.get("pattern_entropy") if transition_row else None,
        "max_stable_run_length": transition_row.get("max_stable_run_length") if transition_row else None,
        "onset_events": {
            "identity_capture_onset_model": transition_row.get("identity_capture_onset_model") if transition_row else None,
            "cycle_to_line_onset_model": transition_row.get("cycle_to_line_onset_model") if transition_row else None,
            "line_to_cycle_onset_model": transition_row.get("line_to_cycle_onset_model") if transition_row else None,
        },
    }


def signature_row(layer_profile: dict[str, Any], pattern_row: dict[str, Any], transition_row: dict[str, Any] | None) -> dict[str, Any]:
    model_key = str(layer_profile.get("model_key"))
    prompt_set_id = str(layer_profile.get("prompt_set_id"))
    compatibilities = assigned_compatibilities(pattern_row)
    indicators = residual_indicators(layer_profile, pattern_row, transition_row)
    raw_layer_count = layer_profile.get("layer_count")
    layer_count = int(raw_layer_count) if isinstance(raw_layer_count, int) else None
    reasons = novelty_reasons(indicators, compatibilities, layer_count)
    status = open_set_status(reasons, compatibilities, layer_count)
    return {
        "signature_id": profile_key(model_key, prompt_set_id),
        "scope": "model_prompt_profile",
        "model_key": model_key,
        "prompt_set_id": prompt_set_id,
        "concept_family": layer_profile.get("concept_family"),
        "ground_truth_topology": layer_profile.get("ground_truth_topology"),
        "source_refs": {
            "layer_profile": {"model_key": model_key, "prompt_set_id": prompt_set_id},
            "pattern_catalog": {"model_key": model_key, "prompt_set_id": prompt_set_id},
            "transition_matrix": {"prompt_set_id": prompt_set_id} if transition_row else None,
        },
        "structural_signature": structural_signature(layer_profile, pattern_row, transition_row),
        "compatible_frames": compatibilities,
        "residual_indicators": indicators,
        "open_set_status": status,
        "novelty_reasons": reasons,
        "recommended_next_observation": recommended_next_observation(status, reasons),
        "claim_classification": OPEN_REGISTRY_CLAIM_CLASSIFICATION,
    }


def recommended_next_observation(status: str, reasons: list[str]) -> str:
    if status == "insufficient_evidence":
        return "collect more layer/profile rows before assigning observer-frame compatibility"
    if "high_unexplained_residual_share" in reasons:
        return "add candidate observer frames or inspect decomposition residuals with synthetic controls"
    if "high_scale_volatility" in reasons or "multiple_scale_phase_candidates" in reasons:
        return "run model-scale sensitivity and prompt-surface ablations before naming a new frame"
    if "low_margin_competition_present" in reasons or "multiple_close_frame_matches" in reasons:
        return "run metric-row sensitivity and preserve mixed-frame interpretation"
    if status == "known_compatible":
        return "use as current-frame-compatible reference, not as proof of latent structure"
    return "preserve signature and compare against future observer-frame candidates"


def novel_frame_candidates(signatures: list[dict[str, Any]]) -> list[dict[str, Any]]:
    candidates: list[dict[str, Any]] = []
    grouped: dict[tuple[str, ...], list[dict[str, Any]]] = {}
    for row in signatures:
        if row.get("open_set_status") not in {"novel_candidate", "ambiguous_low_margin"}:
            continue
        key = tuple(row.get("novelty_reasons", [])) or ("unclassified_novelty",)
        grouped.setdefault(key, []).append(row)
    for index, (reasons, rows) in enumerate(sorted(grouped.items()), start=1):
        candidates.append(
            {
                "candidate_id": f"novel_candidate_{index:03d}",
                "source_signature_ids": [str(row["signature_id"]) for row in rows],
                "novelty_reasons": list(reasons),
                "suggested_observer_frame": {
                    "frame_kind": "candidate_open_set_observer_frame",
                    "proposed_name": "__".join(reasons)[:120],
                    "minimal_signature": {
                        "open_set_statuses": sorted({str(row["open_set_status"]) for row in rows}),
                        "prompt_set_ids": sorted({str(row["prompt_set_id"]) for row in rows}),
                    },
                },
                "recommended_next_observation": rows[0].get("recommended_next_observation"),
                "claim_classification": OPEN_REGISTRY_CLAIM_CLASSIFICATION,
            }
        )
    return candidates


def count_statuses(rows: list[dict[str, Any]]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for row in rows:
        status = str(row.get("open_set_status"))
        counts[status] = counts.get(status, 0) + 1
    return dict(sorted(counts.items()))


def build_open_registry(layer_profile: dict[str, Any], pattern_catalog: dict[str, Any], transition_matrix: dict[str, Any]) -> dict[str, Any]:
    patterns = pattern_by_key(pattern_catalog)
    transitions = transition_by_prompt(transition_matrix)
    signatures: list[dict[str, Any]] = []
    for profile in layer_profile.get("profiles", []):
        if not isinstance(profile, dict) or not profile.get("model_key") or not profile.get("prompt_set_id"):
            continue
        key = profile_key(str(profile["model_key"]), str(profile["prompt_set_id"]))
        pattern_row = patterns.get(key)
        if pattern_row is None:
            continue
        signatures.append(signature_row(profile, pattern_row, transitions.get(str(profile["prompt_set_id"]))))
    candidates = novel_frame_candidates(signatures)
    return {
        "schema_version": OPEN_REGISTRY_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": OPEN_REGISTRY_EVIDENCE_CLASS,
        "claim_classification": OPEN_REGISTRY_CLAIM_CLASSIFICATION,
        "diagnostic_name": "open_set_tomology_registry",
        "source_layer_profile_schema_version": layer_profile.get("schema_version"),
        "source_layer_profile_claim_classification": layer_profile.get("claim_classification"),
        "source_pattern_catalog_schema_version": pattern_catalog.get("schema_version"),
        "source_pattern_catalog_claim_classification": pattern_catalog.get("claim_classification"),
        "source_transition_matrix_schema_version": transition_matrix.get("schema_version"),
        "source_transition_matrix_claim_classification": transition_matrix.get("claim_classification"),
        "observer_frame_registry": observer_frame_registry(),
        "structural_signature_count": len(signatures),
        "open_set_summary": {
            "status_counts": count_statuses(signatures),
            "novel_candidate_count": len(candidates),
            "signature_count": len(signatures),
        },
        "structural_signatures": signatures,
        "novel_frame_candidates": candidates,
        "claim_ledger": CLAIM_LEDGER,
        "limitations": [
            "metadata-only open-set registry over tomology scalar signatures; not benchmark evidence",
            "observer-frame compatibility is epistemic and self-extensible, not a closed regime taxonomy",
            "novel candidates are prompts for future observer-frame design, not discovered ground-truth geometries",
            "uses existing tomology artifacts and does not recompute activations, distances, gates, or model outputs",
            "does not render raw distance matrices, prompt text, logits, activations, hidden states, top-token rows, tensors, metric arrays, W&B internals, or model weights",
            "does not validate SNO, H1, H2, topology recovery, behavior alignment, intervention readiness, or production readiness",
        ],
    }


def render_markdown(registry: dict[str, Any]) -> str:
    lines = [
        "# Open-Set Tomology Registry",
        "",
        "## Claim Classification",
        "",
        f"`{registry['claim_classification']}`",
        "",
        "## Evidence Class",
        "",
        f"`{registry['evidence_class']}`",
        "",
        "## Summary",
        "",
        f"- Structural signatures: `{registry['structural_signature_count']}`",
        f"- Status counts: `{json.dumps(registry['open_set_summary']['status_counts'], sort_keys=True)}`",
        f"- Novel candidate groups: `{registry['open_set_summary']['novel_candidate_count']}`",
        "- Raw payload content rendered: `false`",
        "",
        "## Observer Frame Registry",
        "",
        "| Frame | Kind | Status | Definition |",
        "| --- | --- | --- | --- |",
    ]
    for frame in registry.get("observer_frame_registry", []):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(frame.get("frame_id", "")),
                    str(frame.get("frame_kind", "")),
                    str(frame.get("status", "")),
                    str(frame.get("definition", "")).replace("|", "/"),
                ]
            )
            + " |"
        )
    lines.extend(["", "## Structural Signatures", ""])
    lines.extend(
        [
            "| Signature | Status | Top Compatible Frame | Top Score | Next Observation |",
            "| --- | --- | --- | ---: | --- |",
        ]
    )
    for row in registry.get("structural_signatures", []):
        top = row.get("compatible_frames", [{}])[0] if row.get("compatible_frames") else {}
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.get("signature_id", "")),
                    str(row.get("open_set_status", "")),
                    str(top.get("frame_id", "")),
                    format_float(top.get("compatibility")),
                    str(row.get("recommended_next_observation", "")).replace("|", "/"),
                ]
            )
            + " |"
        )
    lines.extend(["", "## Novel Frame Candidates", ""])
    if registry.get("novel_frame_candidates"):
        for candidate in registry["novel_frame_candidates"]:
            lines.append(f"- `{candidate['candidate_id']}`: {', '.join(candidate['novelty_reasons'])}")
    else:
        lines.append("- None under current diagnostic rules.")
    lines.extend(["", "## Claim Ledger", ""])
    lines.extend([f"- `{claim['claim_type']}`: {claim['statement']}" for claim in registry["claim_ledger"]])
    lines.extend(["", "## Limitations", ""])
    lines.extend([f"- {limitation}" for limitation in registry["limitations"]])
    lines.append("")
    return "\n".join(lines)


def write_registry_package(registry: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "open_tomology_registry.json"
    markdown_path = output_dir / "open_tomology_registry.md"
    write_json(json_path, registry)
    markdown_path.write_text(render_markdown(registry))
    return {"json": str(json_path), "markdown": str(markdown_path)}


def load_registry_package(report_dir: Path) -> tuple[dict[str, Any], str]:
    json_path = report_dir / "open_tomology_registry.json"
    markdown_path = report_dir / "open_tomology_registry.md"
    if not json_path.exists():
        raise ValueError(f"missing open_tomology_registry.json in {report_dir}")
    if not markdown_path.exists():
        raise ValueError(f"missing open_tomology_registry.md in {report_dir}")
    return load_json(json_path), markdown_path.read_text()


def validate_registry_package(report_dir: Path) -> dict[str, Any]:
    registry, markdown = load_registry_package(report_dir)
    errors: list[str] = []
    if registry.get("schema_version") != OPEN_REGISTRY_SCHEMA_VERSION:
        errors.append("invalid_registry_schema_version")
    if registry.get("evidence_class") != OPEN_REGISTRY_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if registry.get("claim_classification") != OPEN_REGISTRY_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    expected_sources = [
        ("source_layer_profile_schema_version", TOMOLOGY_LAYER_PROFILE_SCHEMA_VERSION),
        ("source_layer_profile_claim_classification", TOMOLOGY_LAYER_PROFILE_CLAIM_CLASSIFICATION),
        ("source_pattern_catalog_schema_version", TOMOLOGY_PATTERN_CATALOG_SCHEMA_VERSION),
        ("source_pattern_catalog_claim_classification", TOMOLOGY_PATTERN_CATALOG_CLAIM_CLASSIFICATION),
        ("source_transition_matrix_schema_version", TOMOLOGY_TRANSITION_MATRIX_SCHEMA_VERSION),
        ("source_transition_matrix_claim_classification", TOMOLOGY_TRANSITION_MATRIX_CLAIM_CLASSIFICATION),
    ]
    for key, expected in expected_sources:
        if registry.get(key) != expected:
            errors.append(f"invalid_{key}")
    if registry.get("structural_signature_count") != len(registry.get("structural_signatures", [])):
        errors.append("structural_signature_count_mismatch")
    if not registry.get("observer_frame_registry"):
        errors.append("missing_observer_frame_registry")
    if not registry.get("structural_signatures"):
        errors.append("missing_structural_signatures")
    if not registry.get("claim_ledger"):
        errors.append("missing_claim_ledger")
    for frame in registry.get("observer_frame_registry", []):
        if not all(frame.get(key) for key in ["frame_id", "status", "definition", "limitations"]):
            errors.append("incomplete_observer_frame")
            break
    for row in registry.get("structural_signatures", []):
        required = ["signature_id", "scope", "source_refs", "structural_signature", "compatible_frames", "open_set_status"]
        if not all(key in row for key in required):
            errors.append("incomplete_structural_signature")
            break
        if row.get("open_set_status") not in OPEN_SET_STATUSES:
            errors.append("invalid_open_set_status")
            break
    required_markdown = [
        "# Open-Set Tomology Registry",
        "## Claim Classification",
        "## Evidence Class",
        "## Summary",
        "## Observer Frame Registry",
        "## Structural Signatures",
        "## Novel Frame Candidates",
        "## Claim Ledger",
        "## Limitations",
    ]
    if any(text not in markdown for text in required_markdown):
        errors.append("missing_required_markdown_sections")
    combined = f"{json.dumps(registry, sort_keys=True).lower()}\n{markdown.lower()}"
    prohibited = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in combined]
    if prohibited:
        errors.append("prohibited_raw_or_claim_text_present")
    return {
        "schema_version": OPEN_REGISTRY_VALIDATION_SCHEMA_VERSION,
        "evidence_class": OPEN_REGISTRY_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": OPEN_REGISTRY_VALIDATION_CLAIM_CLASSIFICATION,
        "report_dir": str(report_dir),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "structural_signature_count": registry.get("structural_signature_count"),
        "prohibited_substrings_present": prohibited,
        "limitations": [
            "open-registry package validation checks metadata package completeness and obvious raw-payload leak markers only",
            "does not validate SNO, H1, H2, topology recovery, behavior alignment, intervention readiness, or production readiness",
        ],
    }


def run_registry(args: argparse.Namespace) -> Path:
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    registry = build_open_registry(
        load_json(Path(args.layer_profile).resolve()),
        load_json(Path(args.pattern_catalog).resolve()),
        load_json(Path(args.transition_matrix).resolve()),
    )
    write_json(output, registry)
    print(json.dumps({"registry": str(output), "structural_signature_count": registry["structural_signature_count"], "valid": True}, indent=2, sort_keys=True))
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a metadata-only open-set tomology registry from tomology diagnostic artifacts.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--layer-profile", required=True, type=Path)
    parser.add_argument("--pattern-catalog", required=True, type=Path)
    parser.add_argument("--transition-matrix", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    run_registry(build_parser().parse_args(argv))


def package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a metadata-only open-set tomology registry package.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--layer-profile", required=True, type=Path)
    parser.add_argument("--pattern-catalog", required=True, type=Path)
    parser.add_argument("--transition-matrix", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    assert_path_outside_repo(output_dir, repo_root)
    registry = build_open_registry(
        load_json(Path(args.layer_profile).resolve()),
        load_json(Path(args.pattern_catalog).resolve()),
        load_json(Path(args.transition_matrix).resolve()),
    )
    paths = write_registry_package(registry, output_dir)
    validation = validate_registry_package(output_dir)
    print(json.dumps({"paths": paths, "validation": validation}, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only open-set tomology registry package.")
    parser.add_argument("--report-dir", required=True, type=Path)
    validation = validate_registry_package(Path(parser.parse_args(argv).report_dir).resolve())
    print(json.dumps(validation, indent=2, sort_keys=True))
    if not validation["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
