from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from neural_geometry.model_registry import DEFAULT_REGISTRY_ID, load_model_spec
from neural_geometry.prompt_sets import PromptSet, load_prompt_set
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, default_lab_paths, model_cache_snapshot_path, utc_timestamp


SCHEMA_VERSION = "sno.prompt_set_behavior_diagnostic.v0"
EVIDENCE_CLASS = "DIAGNOSTIC_ONLY"


def normalize_surface(text: str) -> str:
    return re.sub(r"\s+", " ", text.strip().strip(".,;:!?)]}")).lower()


def expected_behavior_label(prompt_set: PromptSet, prompt_index: int) -> str | None:
    operation = prompt_set.operation
    if operation and operation.get("type") in {"modular_addition", "cyclic_offset_addition"}:
        field = str(operation.get("expected_label_field", "expected_label"))
        value = prompt_set.prompt_records[prompt_index].get(field)
        return str(value) if isinstance(value, str) and value else None

    if not prompt_set.structure or prompt_set.structure.get("type") != "cycle":
        return None
    labels: list[str] = []
    for label in prompt_set.labels:
        if label not in labels:
            labels.append(label)
    prompt_text = prompt_set.prompt_texts[prompt_index]
    mentions: list[tuple[int, str]] = []
    for label in sorted(labels, key=len, reverse=True):
        pattern = re.compile(rf"(?<![A-Za-z0-9#]){re.escape(label)}(?![A-Za-z0-9#])", re.IGNORECASE)
        mentions.extend((match.start(), label) for match in pattern.finditer(prompt_text))
    if not mentions:
        return None
    query_label = sorted(mentions)[-1][1]
    return labels[(labels.index(query_label) + 1) % len(labels)]


def token_hit_rank(token_texts: list[str], expected_label: str) -> int | None:
    expected = normalize_surface(expected_label)
    for rank, token_text in enumerate(token_texts, start=1):
        if normalize_surface(token_text) == expected:
            return rank
    return None


def summarize_hits(hit_ranks: list[int | None], prompt_count: int) -> dict[str, Any]:
    top1 = sum(1 for rank in hit_ranks if rank is not None and rank <= 1)
    top3 = sum(1 for rank in hit_ranks if rank is not None and rank <= 3)
    top5 = sum(1 for rank in hit_ranks if rank is not None and rank <= 5)
    topk = sum(1 for rank in hit_ranks if rank is not None)
    ranks = [rank for rank in hit_ranks if rank is not None]
    return {
        "top1_hit_count": top1,
        "top3_hit_count": top3,
        "top5_hit_count": top5,
        "topk_hit_count": topk,
        "top1_hit_rate": top1 / prompt_count if prompt_count else 0.0,
        "top3_hit_rate": top3 / prompt_count if prompt_count else 0.0,
        "top5_hit_rate": top5 / prompt_count if prompt_count else 0.0,
        "topk_hit_rate": topk / prompt_count if prompt_count else 0.0,
        "mean_hit_rank": sum(ranks) / len(ranks) if ranks else None,
    }


def build_behavior_report(args: argparse.Namespace) -> dict[str, Any]:
    repo_root = Path(args.repo_root).resolve()
    paths = default_lab_paths()
    model_spec = load_model_spec(repo_root, args.model_key, args.model_registry)
    model_id = args.model_id or model_spec.model_id
    revision = args.revision or model_spec.revision
    prompt_set = load_prompt_set(repo_root, args.prompt_set)
    snapshot_path = model_cache_snapshot_path(paths.hf_hub_cache, model_id, revision)
    if not snapshot_path.exists():
        raise RuntimeError(f"expected downloaded model snapshot at {snapshot_path}")

    tokenizer = AutoTokenizer.from_pretrained(
        model_id,
        revision=revision,
        cache_dir=str(paths.hf_hub_cache),
        local_files_only=args.local_files_only,
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        cache_dir=str(paths.hf_hub_cache),
        local_files_only=args.local_files_only,
    )
    model.eval()

    hit_ranks: list[int | None] = []
    template_stats: dict[str, list[int | None]] = {}
    with torch.inference_mode():
        for index, record in enumerate(prompt_set.prompt_records):
            expected = expected_behavior_label(prompt_set, index)
            if expected is None:
                hit_ranks.append(None)
                continue
            encoded = tokenizer(record["text"], return_tensors="pt")
            logits = model(**encoded).logits[0, -1]
            _, token_ids = torch.topk(logits, k=args.top_k)
            token_texts = [tokenizer.decode([int(token_id)]) for token_id in token_ids]
            rank = token_hit_rank(token_texts, expected)
            hit_ranks.append(rank)
            template_id = str(record.get("template_id", "default"))
            template_stats.setdefault(template_id, []).append(rank)

    return {
        "schema_version": SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": EVIDENCE_CLASS,
        "model_key": args.model_key,
        "model_id": model_id,
        "model_revision": revision,
        "prompt_set_id": prompt_set.prompt_set_id,
        "prompt_set_sha256": prompt_set.checksum,
        "prompt_count": len(prompt_set.prompt_ids),
        "top_k": args.top_k,
        "operation_type": prompt_set.operation.get("type") if prompt_set.operation else None,
        "operation_modulus": prompt_set.operation.get("modulus") if prompt_set.operation else None,
        "overall": summarize_hits(hit_ranks, len(hit_ranks)),
        "templates": {
            template_id: summarize_hits(ranks, len(ranks)) for template_id, ranks in sorted(template_stats.items())
        },
        "limitations": [
            "metadata-only aggregate behavior diagnostic; not a benchmark or causal mechanism claim",
            "does not persist prompt text, logits, activations, hidden states, tensors, probabilities, or raw top-token rows",
            "exact token-surface matching can miss multi-token, formatted, or semantically equivalent answers",
            "top-k next-token behavior does not validate SNO, topology recovery, H1/H2, or steering claims",
        ],
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def run(args: argparse.Namespace) -> Path:
    repo_root = Path(args.repo_root).resolve()
    output = Path(args.output).resolve()
    assert_path_outside_repo(output, repo_root)
    report = build_behavior_report(args)
    write_json(output, report)
    print(json.dumps({"output": str(output), "valid": True, "top1_hit_rate": report["overall"]["top1_hit_rate"]}, indent=2, sort_keys=True))
    return output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run a metadata-only prompt-set next-token behavior diagnostic.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--model-key", required=True)
    parser.add_argument("--model-registry", default=DEFAULT_REGISTRY_ID)
    parser.add_argument("--model-id")
    parser.add_argument("--revision")
    parser.add_argument("--prompt-set", required=True)
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--local-files-only", action=argparse.BooleanOptionalAction, default=True)
    return parser


def main(argv: list[str] | None = None) -> None:
    run(build_parser().parse_args(argv))


if __name__ == "__main__":
    main()
