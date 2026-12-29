from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

from neural_geometry.cyclic_benchmark_gates import load_json, prompt_set_control_category, write_json
from neural_geometry.prompt_sets import PromptSet, load_prompt_set
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


BEHAVIOR_DIAGNOSTIC_SCHEMA_VERSION = "sno.cyclic_behavior_diagnostics.v0"
BEHAVIOR_DIAGNOSTIC_EVIDENCE_CLASS = "CYCLIC_BEHAVIOR_DIAGNOSTIC"
BEHAVIOR_DIAGNOSTIC_CLAIM_CLASSIFICATION = "diagnostic_not_benchmark_claim"


def normalize_surface(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().strip(".,;:!?)]}")).lower()


def natural_label_order(prompt_set: PromptSet) -> list[str]:
    seen: set[str] = set()
    labels: list[str] = []
    for label in prompt_set.labels:
        if label not in seen:
            labels.append(label)
            seen.add(label)
    return labels


def label_mentions(text: str, labels: list[str]) -> list[tuple[int, int, str]]:
    mentions: list[tuple[int, int, str]] = []
    for label in sorted(labels, key=len, reverse=True):
        pattern = re.compile(rf"(?<![A-Za-z0-9#]){re.escape(label)}(?![A-Za-z0-9#])", re.IGNORECASE)
        for match in pattern.finditer(text):
            mentions.append((match.start(), match.end(), label))
    return sorted(mentions, key=lambda item: (item[0], item[1]))


def expected_surface_successor(prompt_set: PromptSet, prompt_index: int) -> str | None:
    labels = natural_label_order(prompt_set)
    if not labels:
        return None
    mentions = label_mentions(prompt_set.prompt_texts[prompt_index], labels)
    if not mentions:
        return None
    query_label = mentions[-1][2]
    query_index = labels.index(query_label)
    if prompt_set.structure and prompt_set.structure.get("type") == "cycle":
        return labels[(query_index + 1) % len(labels)]
    if prompt_set.structure and prompt_set.structure.get("type") == "line" and query_index + 1 < len(labels):
        return labels[query_index + 1]
    return None


def expected_arithmetic_result(prompt_set: PromptSet, prompt_index: int) -> str | None:
    operation = getattr(prompt_set, "operation", None)
    if not operation or operation.get("type") not in {"modular_addition", "cyclic_offset_addition"}:
        return None
    expected_label_field = str(operation.get("expected_label_field", "expected_label"))
    prompt_records = getattr(prompt_set, "prompt_records", [])
    if prompt_index >= len(prompt_records):
        return None
    expected_label = prompt_records[prompt_index].get(expected_label_field)
    return str(expected_label) if isinstance(expected_label, str) and expected_label else None


def expected_behavior_label(prompt_set: PromptSet, prompt_index: int) -> str | None:
    return expected_arithmetic_result(prompt_set, prompt_index) or expected_surface_successor(prompt_set, prompt_index)


def read_behavior_rows(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line_number, line in enumerate(path.read_text().splitlines(), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        if not isinstance(row, dict):
            raise ValueError(f"behavior row {line_number} must be a JSON object")
        rows.append(row)
    return rows


def token_hit_rank(row: dict[str, Any], expected_label: str) -> tuple[int | None, float | None]:
    expected = normalize_surface(expected_label)
    top_tokens = row.get("top_tokens")
    if not isinstance(top_tokens, list):
        raise ValueError("behavior row must contain top_tokens list")
    for rank, token in enumerate(top_tokens, start=1):
        if not isinstance(token, dict):
            continue
        token_text = normalize_surface(str(token.get("token_text", "")))
        if token_text == expected:
            probability = token.get("probability")
            return rank, float(probability) if isinstance(probability, int | float) else None
    return None, None


def family_behavior_summary(
    *,
    prompt_item: dict[str, Any],
    prompt_set: PromptSet,
    rows_by_prompt_id: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    operation = getattr(prompt_set, "operation", None)
    evaluated = 0
    top1_hits = 0
    top3_hits = 0
    top5_hits = 0
    hit_ranks: list[int] = []
    hit_probabilities: list[float] = []
    missing_behavior_rows: list[str] = []
    no_expected_successor_count = 0

    for prompt_index, prompt_id in enumerate(prompt_set.prompt_ids):
        expected = expected_behavior_label(prompt_set, prompt_index)
        if expected is None:
            no_expected_successor_count += 1
            continue
        row = rows_by_prompt_id.get(prompt_id)
        if row is None:
            missing_behavior_rows.append(prompt_id)
            continue
        evaluated += 1
        rank, probability = token_hit_rank(row, expected)
        if rank is None:
            continue
        hit_ranks.append(rank)
        if probability is not None:
            hit_probabilities.append(probability)
        top1_hits += int(rank <= 1)
        top3_hits += int(rank <= 3)
        top5_hits += int(rank <= 5)

    def rate(count: int) -> float:
        return count / evaluated if evaluated else 0.0

    return {
        "prompt_set_id": prompt_set.prompt_set_id,
        "role": str(prompt_item.get("role", "")),
        "control_category": prompt_set_control_category(prompt_item),
        "ground_truth_topology": str(prompt_item.get("ground_truth_topology", "")),
        "structure_type": prompt_set.structure.get("type") if prompt_set.structure else None,
        "operation_type": operation.get("type") if isinstance(operation, dict) else None,
        "operation_modulus": operation.get("modulus") if isinstance(operation, dict) else None,
        "prompt_count": len(prompt_set.prompt_ids),
        "evaluated_prompt_count": evaluated,
        "missing_behavior_row_count": len(missing_behavior_rows),
        "no_expected_successor_count": no_expected_successor_count,
        "top1_hit_count": top1_hits,
        "top3_hit_count": top3_hits,
        "top5_hit_count": top5_hits,
        "top1_hit_rate": rate(top1_hits),
        "top3_hit_rate": rate(top3_hits),
        "top5_hit_rate": rate(top5_hits),
        "mean_hit_rank": sum(hit_ranks) / len(hit_ranks) if hit_ranks else None,
        "mean_hit_probability": sum(hit_probabilities) / len(hit_probabilities) if hit_probabilities else None,
    }


def build_behavior_diagnostics(
    *, execution_plan: dict[str, Any], behavior_rows: list[dict[str, Any]], repo_root: Path
) -> dict[str, Any]:
    rows_by_prompt_id = {str(row["prompt_id"]): row for row in behavior_rows}
    prompt_items = [item for item in execution_plan.get("prompt_sets", []) if isinstance(item, dict)]
    families = [
        family_behavior_summary(
            prompt_item=prompt_item,
            prompt_set=load_prompt_set(repo_root, str(prompt_item["prompt_set_id"])),
            rows_by_prompt_id=rows_by_prompt_id,
        )
        for prompt_item in prompt_items
    ]
    evaluated_total = sum(int(family["evaluated_prompt_count"]) for family in families)
    top1_total = sum(int(family["top1_hit_count"]) for family in families)
    top5_total = sum(int(family["top5_hit_count"]) for family in families)
    return {
        "schema_version": BEHAVIOR_DIAGNOSTIC_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "benchmark_id": execution_plan.get("benchmark_id"),
        "evidence_class": BEHAVIOR_DIAGNOSTIC_EVIDENCE_CLASS,
        "claim_classification": BEHAVIOR_DIAGNOSTIC_CLAIM_CLASSIFICATION,
        "model_ref": execution_plan.get("model_ref"),
        "frame_policy": execution_plan.get("frame_policy"),
        "family_count": len(families),
        "behavior_row_count": len(behavior_rows),
        "evaluated_prompt_count": evaluated_total,
        "overall_top1_hit_rate": top1_total / evaluated_total if evaluated_total else 0.0,
        "overall_top5_hit_rate": top5_total / evaluated_total if evaluated_total else 0.0,
        "families": families,
        "limitations": [
            "diagnostic behavior report only; does not alter G3, G4, or G5 gate outcomes",
            "uses persisted top-token text and public prompt-set labels only; does not write logits, activations, hidden states, prompt text, or raw top-token rows into the report",
            "surface-successor matching is exact after normalization and can miss multi-token or alternate valid continuations",
            "modular-addition expected labels are read from public prompt-set operation metadata; this tests surface behavior only, not causal arithmetic computation",
            "does not validate SNO, H1/H2, topology recovery, behavior alignment, or steering claims",
        ],
    }


def run_diagnostics(args: argparse.Namespace) -> Path:
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    report = build_behavior_diagnostics(
        execution_plan=load_json(Path(args.execution_plan).resolve()),
        behavior_rows=read_behavior_rows(Path(args.behavior).resolve()),
        repo_root=repo_root,
    )
    write_json(output, report)
    print(json.dumps({"diagnostics": str(output), "family_count": report["family_count"], "valid": True}, indent=2, sort_keys=True))
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build diagnostic behavior report for cyclic benchmark prompt families.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--execution-plan", required=True, type=Path)
    parser.add_argument("--behavior", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser


def main(argv: list[str] | None = None) -> None:
    run_diagnostics(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
