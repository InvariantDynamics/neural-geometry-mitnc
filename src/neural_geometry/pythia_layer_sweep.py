from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


LAYER_SWEEP_SCHEMA_VERSION = "sno.pythia_layer_sweep_summary.v0"
LAYER_SWEEP_EVIDENCE_CLASS = "EXPLORATORY_PYTHIA_LAYER_SWEEP_SUMMARY"
LAYER_SWEEP_CLAIM_CLASSIFICATION = "pythia_layer_sweep_not_benchmark_claim"
LAYER_SWEEP_VALIDATION_SCHEMA_VERSION = "sno.pythia_layer_sweep_summary_validation.v0"
LAYER_SWEEP_VALIDATION_EVIDENCE_CLASS = "PYTHIA_LAYER_SWEEP_SUMMARY_VALIDATION"
LAYER_SWEEP_VALIDATION_CLAIM_CLASSIFICATION = "layer_sweep_validation_not_benchmark_claim"

POSITIVE_PROMPT_SETS = {"weekdays_v0", "months_v0", "letters_multitemplate_v0"}
CONTROL_PROMPT_SETS = {
    "weekdays_shuffled_labels_v0",
    "months_shuffled_labels_v0",
    "letters_multitemplate_shuffled_labels_v0",
}
PROHIBITED_RENDERED_SUBSTRINGS = [
    "prompt_text",
    "top_tokens",
    "raw_logits",
    "hidden_states",
    "model_output",
    ".safetensors",
    ".jsonl",
    "final_token_layers",
    "validated sno",
    "proves topology recovery",
    "steering safe",
    "production ready",
]

PYTHIA_MODEL_KEY_BY_MODEL_ID = {
    "EleutherAI/pythia-70m-deduped": "pythia70m",
    "EleutherAI/pythia-160m-deduped": "pythia160m",
    "EleutherAI/pythia-410m-deduped": "pythia410m",
    "EleutherAI/pythia-1b-deduped": "pythia1b",
    "EleutherAI/pythia-1.4b-deduped": "pythia1_4b",
    "EleutherAI/pythia-2.8b-deduped": "pythia2_8b",
    "EleutherAI/pythia-6.9b-deduped": "pythia6_9b",
    "EleutherAI/pythia-12b-deduped": "pythia12b",
}


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object at {path}")
    return payload


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def format_float(value: Any) -> str:
    if isinstance(value, int | float) and not isinstance(value, bool):
        return f"{value:.6f}"
    return ""


def inferred_model_key(report: dict[str, Any]) -> str | None:
    explicit = report.get("model_key")
    if explicit:
        return str(explicit)
    model_id = report.get("model_id")
    return PYTHIA_MODEL_KEY_BY_MODEL_ID.get(str(model_id)) if model_id else None


def prompt_set_role(prompt_set_id: str) -> str:
    if prompt_set_id in POSITIVE_PROMPT_SETS:
        return "positive"
    if prompt_set_id in CONTROL_PROMPT_SETS:
        return "shuffled_control"
    return "other"


def scalar_metric_row(report: dict[str, Any], report_path: Path, layer: dict[str, Any], metric_name: str, metric: dict[str, Any]) -> dict[str, Any]:
    prompt_set_id = str(report.get("prompt_set_id", ""))
    return {
        "prompt_set_id": prompt_set_id,
        "role": prompt_set_role(prompt_set_id),
        "run_id": report.get("run_id"),
        "source_report_path": str(report_path),
        "model_key": inferred_model_key(report),
        "model_id": report.get("model_id"),
        "model_revision": report.get("model_revision"),
        "concept_family": report.get("concept_family"),
        "ground_truth_topology": report.get("ground_truth_topology"),
        "structure_type": report.get("structure_type"),
        "layer_index": layer.get("layer_index"),
        "metric": metric_name,
        "observed_spearman": metric.get("observed_spearman"),
        "permutation_percentile": metric.get("permutation_percentile"),
        "p_upper": metric.get("p_upper"),
        "passed_exploratory_gate": metric.get("passed_exploratory_gate"),
    }


def metric_rows_from_report(report_path: Path) -> list[dict[str, Any]]:
    report = read_json(report_path)
    rows: list[dict[str, Any]] = []
    for layer in report.get("layers", []):
        if not isinstance(layer, dict):
            continue
        metrics = layer.get("metrics", {})
        if not isinstance(metrics, dict):
            continue
        for metric_name, metric in metrics.items():
            if isinstance(metric, dict):
                rows.append(scalar_metric_row(report, report_path, layer, str(metric_name), metric))
    return rows


def source_report_summary(report_path: Path) -> dict[str, Any]:
    report = read_json(report_path)
    layers = [layer.get("layer_index") for layer in report.get("layers", []) if isinstance(layer, dict)]
    prompt_set_id = str(report.get("prompt_set_id", ""))
    return {
        "path": str(report_path),
        "run_id": report.get("run_id"),
        "model_key": inferred_model_key(report),
        "model_id": report.get("model_id"),
        "model_revision": report.get("model_revision"),
        "prompt_set_id": prompt_set_id,
        "role": prompt_set_role(prompt_set_id),
        "concept_family": report.get("concept_family"),
        "ground_truth_topology": report.get("ground_truth_topology"),
        "structure_type": report.get("structure_type"),
        "layer_indices": layers,
        "exploratory_gate_passed": report.get("exploratory_gate", {}).get("passed"),
        "prompt_text_persisted": report.get("prompt_text_persisted", False),
    }


def numeric(value: Any) -> float | None:
    if isinstance(value, int | float) and not isinstance(value, bool):
        return float(value)
    return None


def row_sort_key(row: dict[str, Any]) -> tuple[bool, float, float]:
    return (
        row.get("passed_exploratory_gate") is True,
        numeric(row.get("permutation_percentile")) or float("-inf"),
        numeric(row.get("observed_spearman")) or float("-inf"),
    )


def best_by_prompt_set(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        prompt_set_id = str(row.get("prompt_set_id") or "")
        if prompt_set_id:
            grouped.setdefault(prompt_set_id, []).append(row)
    return {prompt_set_id: max(items, key=row_sort_key) for prompt_set_id, items in grouped.items()}


def mean(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def layer_metric_summary(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    layers = sorted([int(row["layer_index"]) for row in rows if isinstance(row.get("layer_index"), int)])
    layers = sorted(set(layers))
    metrics = sorted({str(row.get("metric")) for row in rows if row.get("metric")})
    summaries: list[dict[str, Any]] = []
    for layer_index in layers:
        for metric_name in metrics:
            selected = [row for row in rows if row.get("layer_index") == layer_index and row.get("metric") == metric_name]
            positive_rows = [row for row in selected if row.get("role") == "positive"]
            control_rows = [row for row in selected if row.get("role") == "shuffled_control"]
            positive_spearman = [value for row in positive_rows if (value := numeric(row.get("observed_spearman"))) is not None]
            control_spearman = [value for row in control_rows if (value := numeric(row.get("observed_spearman"))) is not None]
            positive_mean = mean(positive_spearman)
            control_mean = mean(control_spearman)
            summaries.append(
                {
                    "layer_index": layer_index,
                    "metric": metric_name,
                    "positive_count": len(positive_rows),
                    "control_count": len(control_rows),
                    "positive_mean_spearman": positive_mean,
                    "control_mean_spearman": control_mean,
                    "separation": None if positive_mean is None or control_mean is None else positive_mean - control_mean,
                    "positive_pass_count": sum(1 for row in positive_rows if row.get("passed_exploratory_gate") is True),
                    "control_pass_count": sum(1 for row in control_rows if row.get("passed_exploratory_gate") is True),
                }
            )
    return summaries


def best_layer_metric(summaries: list[dict[str, Any]]) -> dict[str, Any] | None:
    eligible = [summary for summary in summaries if numeric(summary.get("separation")) is not None]
    if not eligible:
        return None
    return max(
        eligible,
        key=lambda row: (
            row.get("control_pass_count") == 0,
            numeric(row.get("separation")) or float("-inf"),
            numeric(row.get("positive_mean_spearman")) or float("-inf"),
        ),
    )


def build_layer_sweep_summary(report_paths: list[Path]) -> dict[str, Any]:
    if not report_paths:
        raise ValueError("at least one structure recovery report is required")
    resolved_reports = [path.resolve() for path in report_paths]
    source_reports = [source_report_summary(path) for path in resolved_reports]
    rows = [row for path in resolved_reports for row in metric_rows_from_report(path)]
    summaries = layer_metric_summary(rows)
    prompt_best = best_by_prompt_set(rows)
    model_keys = sorted({str(report.get("model_key")) for report in source_reports if report.get("model_key")})
    model_ids = sorted({str(report.get("model_id")) for report in source_reports if report.get("model_id")})
    revisions = sorted({str(report.get("model_revision")) for report in source_reports if report.get("model_revision")})
    layer_indices = sorted(set([int(row["layer_index"]) for row in rows if isinstance(row.get("layer_index"), int)]))
    prompt_sets = sorted({str(report.get("prompt_set_id")) for report in source_reports if report.get("prompt_set_id")})
    positive_prompt_sets = sorted(set(prompt_sets) & POSITIVE_PROMPT_SETS)
    control_prompt_sets = sorted(set(prompt_sets) & CONTROL_PROMPT_SETS)
    control_best_pass_count = sum(1 for row in prompt_best.values() if row.get("role") == "shuffled_control" and row.get("passed_exploratory_gate") is True)
    return {
        "schema_version": LAYER_SWEEP_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": LAYER_SWEEP_EVIDENCE_CLASS,
        "claim_classification": LAYER_SWEEP_CLAIM_CLASSIFICATION,
        "raw_payload_content_rendered": False,
        "model_keys": model_keys,
        "model_ids": model_ids,
        "model_revisions": revisions,
        "layers": layer_indices,
        "prompt_sets": prompt_sets,
        "positive_prompt_sets": positive_prompt_sets,
        "control_prompt_sets": control_prompt_sets,
        "source_reports": source_reports,
        "metric_row_count": len(rows),
        "best_by_prompt_set": prompt_best,
        "layer_metric_summary": summaries,
        "best_layer_metric_by_mean_separation": best_layer_metric(summaries),
        "positive_best_pass_count": sum(1 for row in prompt_best.values() if row.get("role") == "positive" and row.get("passed_exploratory_gate") is True),
        "control_best_pass_count": control_best_pass_count,
        "surface_flags": {
            "all_positive_prompt_sets_have_best_pass": all(
                prompt_best.get(prompt_set_id, {}).get("passed_exploratory_gate") is True for prompt_set_id in positive_prompt_sets
            ),
            "any_control_prompt_set_has_best_pass": control_best_pass_count > 0,
        },
        "limitations": [
            "metadata-only exploratory layer sweep summary; not benchmark evidence",
            "reads precomputed structure-recovery smoke reports and does not recompute activations, distances, metrics, or gates",
            "reports prompt-set IDs, run IDs, model revisions, layer indices, gate flags, and scalar metric summaries only",
            "does not render prompt text, logits, activations, hidden states, tensors, top-token rows, metric arrays, W&B internals, or model weights",
            "does not validate SNO, topology recovery, behavior alignment, arithmetic mechanisms, H1/H2, intervention readiness, or production readiness",
        ],
    }


def render_markdown(summary: dict[str, Any]) -> str:
    best = summary.get("best_layer_metric_by_mean_separation") or {}
    lines = [
        "# Pythia Layer Sweep Summary",
        "",
        "## Claim Classification",
        "",
        f"`{summary['claim_classification']}`",
        "",
        "## Evidence Class",
        "",
        f"`{summary['evidence_class']}`",
        "",
        "## Sweep Summary",
        "",
        f"- Model keys: `{summary['model_keys']}`",
        f"- Layers: `{summary['layers']}`",
        f"- Prompt sets: `{summary['prompt_sets']}`",
        f"- Metric rows: `{summary['metric_row_count']}`",
        "- Raw payload content rendered: `false`",
        f"- Control prompt set with best-metric pass present: `{str(summary['surface_flags']['any_control_prompt_set_has_best_pass']).lower()}`",
        "",
        "## Best Aggregate Observer Frame",
        "",
    ]
    if best:
        lines.extend(
            [
                f"- Layer: `{best.get('layer_index')}`",
                f"- Metric: `{best.get('metric')}`",
                f"- Positive mean Spearman: `{format_float(best.get('positive_mean_spearman'))}`",
                f"- Control mean Spearman: `{format_float(best.get('control_mean_spearman'))}`",
                f"- Mean separation: `{format_float(best.get('separation'))}`",
                f"- Positive passes: `{best.get('positive_pass_count')}`",
                f"- Control passes: `{best.get('control_pass_count')}`",
            ]
        )
    else:
        lines.append("No aggregate observer frame was available.")
    lines.extend(
        [
            "",
            "## Best Prompt-Set Metrics",
            "",
            "| Prompt Set | Role | Best Layer | Metric | Spearman | Percentile | Gate |",
            "| --- | --- | ---: | --- | ---: | ---: | --- |",
        ]
    )
    for prompt_set_id, row in sorted(summary.get("best_by_prompt_set", {}).items()):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(prompt_set_id),
                    str(row.get("role")),
                    str(row.get("layer_index")),
                    str(row.get("metric")),
                    format_float(row.get("observed_spearman")),
                    format_float(row.get("permutation_percentile")),
                    str(row.get("passed_exploratory_gate")).lower(),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Layer-Metric Rows",
            "",
            "| Layer | Metric | Positive Mean Spearman | Control Mean Spearman | Separation | Positive Passes | Control Passes |",
            "| ---: | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for row in sorted(summary.get("layer_metric_summary", []), key=lambda item: (item.get("layer_index"), str(item.get("metric")))):
        lines.append(
            "| "
            + " | ".join(
                [
                    str(row.get("layer_index")),
                    str(row.get("metric")),
                    format_float(row.get("positive_mean_spearman")),
                    format_float(row.get("control_mean_spearman")),
                    format_float(row.get("separation")),
                    str(row.get("positive_pass_count")),
                    str(row.get("control_pass_count")),
                ]
            )
            + " |"
        )
    lines.extend(["", "## Limitations", ""])
    lines.extend([f"- {limitation}" for limitation in summary["limitations"]])
    lines.append("")
    return "\n".join(lines)


def write_layer_sweep_package(summary: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "summary.json"
    markdown_path = output_dir / "summary.md"
    write_json(json_path, summary)
    markdown_path.write_text(render_markdown(summary))
    return {"json": str(json_path), "markdown": str(markdown_path)}


def load_layer_sweep_package(report_dir: Path) -> tuple[dict[str, Any], str]:
    json_path = report_dir / "summary.json"
    markdown_path = report_dir / "summary.md"
    if not json_path.exists():
        raise ValueError(f"missing summary.json in {report_dir}")
    if not markdown_path.exists():
        raise ValueError(f"missing summary.md in {report_dir}")
    return read_json(json_path), markdown_path.read_text()


def validate_layer_sweep_package(report_dir: Path) -> dict[str, Any]:
    summary, markdown = load_layer_sweep_package(report_dir)
    errors: list[str] = []
    if summary.get("schema_version") != LAYER_SWEEP_SCHEMA_VERSION:
        errors.append("invalid_layer_sweep_schema_version")
    if summary.get("evidence_class") != LAYER_SWEEP_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if summary.get("claim_classification") != LAYER_SWEEP_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if summary.get("raw_payload_content_rendered") is not False:
        errors.append("raw_payload_content_rendered_not_false")
    if not summary.get("model_keys") and not summary.get("model_ids"):
        errors.append("missing_model_identity")
    if not summary.get("layers"):
        errors.append("missing_layers")
    if not summary.get("prompt_sets"):
        errors.append("missing_prompt_sets")
    if not summary.get("best_by_prompt_set"):
        errors.append("missing_best_by_prompt_set")
    if not summary.get("layer_metric_summary"):
        errors.append("missing_layer_metric_summary")
    if summary.get("best_layer_metric_by_mean_separation") is None:
        errors.append("missing_best_layer_metric")
    if any(report.get("prompt_text_persisted") is not False for report in summary.get("source_reports", []) if isinstance(report, dict)):
        errors.append("prompt_text_persisted")
    required_markdown = [
        "# Pythia Layer Sweep Summary",
        "## Claim Classification",
        "## Evidence Class",
        "## Sweep Summary",
        "## Best Aggregate Observer Frame",
        "## Best Prompt-Set Metrics",
        "## Layer-Metric Rows",
        "## Limitations",
    ]
    if [text for text in required_markdown if text not in markdown]:
        errors.append("missing_required_markdown_sections")
    lower_markdown = markdown.lower()
    prohibited_present = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in lower_markdown]
    if prohibited_present:
        errors.append("prohibited_raw_or_claim_text_present")
    return {
        "schema_version": LAYER_SWEEP_VALIDATION_SCHEMA_VERSION,
        "evidence_class": LAYER_SWEEP_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": LAYER_SWEEP_VALIDATION_CLAIM_CLASSIFICATION,
        "report_dir": str(report_dir),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "model_keys": summary.get("model_keys", []),
        "layer_count": len(summary.get("layers", [])),
        "prompt_set_count": len(summary.get("prompt_sets", [])),
        "prohibited_substrings_present": prohibited_present,
        "limitations": [
            "layer-sweep validation checks metadata package completeness and obvious raw-payload leak markers only",
            "does not validate SNO, topology recovery, behavior alignment, arithmetic mechanisms, H1/H2, intervention readiness, or production readiness",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a metadata-only Pythia layer-sweep summary package.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--report",
        action="append",
        default=[],
        required=True,
        type=Path,
        help="Path to a precomputed structure_recovery_report.json file. Repeat for each prompt-set run.",
    )
    parser.add_argument("--output-dir", required=True, type=Path, help="Output directory outside Git for summary.json and summary.md.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    assert_path_outside_repo(output_dir, repo_root)
    summary = build_layer_sweep_summary([Path(path) for path in args.report])
    paths = write_layer_sweep_package(summary, output_dir)
    validation = validate_layer_sweep_package(output_dir)
    print(
        json.dumps(
            {
                "schema_version": "sno.pythia_layer_sweep_summary_write.v0",
                "paths": paths,
                "validation": validation,
            },
            indent=2,
            sort_keys=True,
        )
    )
    if not validation["valid"]:
        raise SystemExit(1)


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a metadata-only Pythia layer-sweep summary package.")
    parser.add_argument("--report-dir", required=True, type=Path)
    report = validate_layer_sweep_package(Path(parser.parse_args(argv).report_dir).resolve())
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
