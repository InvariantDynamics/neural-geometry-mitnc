from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp


COMPARISON_SCHEMA_VERSION = "sno.pythia_family_smoke_comparison.v0"
COMPARISON_EVIDENCE_CLASS = "EXPLORATORY_PYTHIA_FAMILY_SMOKE_COMPARISON"
COMPARISON_CLAIM_CLASSIFICATION = "pythia_family_smoke_comparison_not_benchmark_claim"
COMPARISON_VALIDATION_SCHEMA_VERSION = "sno.pythia_family_smoke_comparison_validation.v0"
COMPARISON_VALIDATION_EVIDENCE_CLASS = "PYTHIA_FAMILY_SMOKE_COMPARISON_VALIDATION"
COMPARISON_VALIDATION_CLAIM_CLASSIFICATION = "comparison_validation_not_benchmark_claim"

DEFAULT_PYTHIA_FAMILY_MODEL_KEYS = ["pythia1b", "pythia1_4b", "pythia2_8b", "pythia6_9b", "pythia12b"]

POSITIVE_PROMPT_SETS = {"weekdays_v0", "months_v0", "letters_multitemplate_v0"}
CONTROL_PROMPT_SETS = {
    "weekdays_shuffled_labels_v0",
    "months_shuffled_labels_v0",
    "letters_multitemplate_shuffled_labels_v0",
}
EXPECTED_PROMPT_SETS = sorted(POSITIVE_PROMPT_SETS | CONTROL_PROMPT_SETS)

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


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object at {path}")
    return payload


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def dict_value(payload: dict[str, Any], key: str) -> dict[str, Any]:
    value = payload.get(key)
    return value if isinstance(value, dict) else {}


def prompt_set_role(prompt_set_id: str) -> str:
    if prompt_set_id in POSITIVE_PROMPT_SETS:
        return "positive"
    if prompt_set_id in CONTROL_PROMPT_SETS:
        return "shuffled_control"
    return "other"


def expected_gate_for_role(role: str) -> bool | None:
    if role == "positive":
        return True
    if role == "shuffled_control":
        return False
    return None


def model_by_key(index: dict[str, Any]) -> dict[str, dict[str, Any]]:
    return {
        str(model["model_key"]): model
        for model in index.get("models", [])
        if isinstance(model, dict) and model.get("model_key")
    }


def reports_for_model(index: dict[str, Any], model_key: str) -> list[dict[str, Any]]:
    reports = [
        report
        for report in index.get("structure_recovery_reports", [])
        if isinstance(report, dict) and report.get("model_key") == model_key
    ]
    return sorted(reports, key=lambda item: (str(item.get("prompt_set_id", "")), str(item.get("run_id", ""))))


def latest_report_by_prompt(reports: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for report in reports:
        prompt_set_id = report.get("prompt_set_id")
        if prompt_set_id:
            grouped.setdefault(str(prompt_set_id), []).append(report)
    return {
        prompt_set_id: sorted(items, key=lambda item: (str(item.get("run_id", "")), str(item.get("path", ""))))[-1]
        for prompt_set_id, items in grouped.items()
    }


def metric_summary(metric: dict[str, Any]) -> dict[str, Any]:
    return {
        "layer_index": metric.get("layer_index"),
        "metric": metric.get("metric"),
        "observed_spearman": metric.get("observed_spearman"),
        "permutation_percentile": metric.get("permutation_percentile"),
        "p_upper": metric.get("p_upper"),
        "passed_exploratory_gate": metric.get("passed_exploratory_gate"),
    }


def smoke_suite_summaries_for_model(index: dict[str, Any], model_key: str) -> list[dict[str, Any]]:
    return [
        {
            "suite_id": suite.get("suite_id"),
            "passed": suite.get("passed"),
            "pair_count": suite.get("pair_count"),
        }
        for suite in index.get("smoke_suite_summaries", [])
        if isinstance(suite, dict) and model_key in set(suite.get("model_keys", []))
    ]


def build_model_summary(index: dict[str, Any], model_key: str) -> dict[str, Any]:
    models = model_by_key(index)
    if model_key not in models:
        raise ValueError(f"model_key {model_key!r} is not present in lab index")
    model = models[model_key]
    report_by_prompt = latest_report_by_prompt(reports_for_model(index, model_key))
    rows = []
    for prompt_set_id in EXPECTED_PROMPT_SETS:
        report = report_by_prompt.get(prompt_set_id)
        role = prompt_set_role(prompt_set_id)
        expected_gate = expected_gate_for_role(role)
        if report is None:
            rows.append(
                {
                    "prompt_set_id": prompt_set_id,
                    "role": role,
                    "present": False,
                    "expected_gate_passed": expected_gate,
                    "observed_gate_passed": None,
                    "matched_expectation": False,
                    "best_metric": None,
                }
            )
            continue
        observed_gate = report.get("exploratory_gate_passed")
        rows.append(
            {
                "prompt_set_id": prompt_set_id,
                "role": role,
                "present": True,
                "run_id": report.get("run_id"),
                "concept_family": report.get("concept_family"),
                "ground_truth_topology": report.get("ground_truth_topology"),
                "structure_type": report.get("structure_type"),
                "layer_indices": report.get("layer_indices"),
                "prompt_text_persisted": report.get("prompt_text_persisted"),
                "expected_gate_passed": expected_gate,
                "observed_gate_passed": observed_gate,
                "matched_expectation": observed_gate == expected_gate,
                "best_metric": metric_summary(dict_value(report, "best_metric")),
            }
        )
    positive_rows = [row for row in rows if row["role"] == "positive"]
    control_rows = [row for row in rows if row["role"] == "shuffled_control"]
    suites = smoke_suite_summaries_for_model(index, model_key)
    return {
        "model_key": model_key,
        "model_id": model.get("model_id"),
        "revision": model.get("revision"),
        "family": model.get("family"),
        "default_layer_indices": model.get("default_layer_indices"),
        "hidden_state_tensor_count": model.get("hidden_state_tensor_count"),
        "hf_snapshot_exists": model.get("hf_snapshot_exists"),
        "rows": rows,
        "structure_recovery_report_count": sum(1 for row in rows if row["present"]),
        "positive_pass_count": sum(1 for row in positive_rows if row["observed_gate_passed"] is True),
        "control_fail_count": sum(1 for row in control_rows if row["observed_gate_passed"] is False),
        "all_expected_reports_present": all(bool(row["present"]) for row in rows),
        "expected_split_pattern_passed": all(bool(row["matched_expectation"]) for row in rows),
        "smoke_suite_summaries": suites,
        "smoke_suite_summary_count": len(suites),
        "all_smoke_suites_passed": bool(suites) and all(suite.get("passed") is True for suite in suites),
    }


def build_comparison(index: dict[str, Any], model_keys: list[str] | None = None) -> dict[str, Any]:
    selected_model_keys = model_keys or DEFAULT_PYTHIA_FAMILY_MODEL_KEYS
    model_summaries = [build_model_summary(index, model_key) for model_key in selected_model_keys]
    return {
        "schema_version": COMPARISON_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "evidence_class": COMPARISON_EVIDENCE_CLASS,
        "claim_classification": COMPARISON_CLAIM_CLASSIFICATION,
        "source_index_schema_version": index.get("schema_version"),
        "source_index_claim_classification": index.get("claim_classification"),
        "model_keys": selected_model_keys,
        "model_count": len(model_summaries),
        "raw_payload_content_rendered": False,
        "family_pattern_passed": all(
            summary["expected_split_pattern_passed"] and summary["all_smoke_suites_passed"]
            for summary in model_summaries
        ),
        "model_summaries": model_summaries,
        "limitations": [
            "metadata-only Pythia family smoke comparison; not benchmark evidence",
            "reads local lab index summaries and does not recompute model activations, distances, metrics, or gates",
            "reports prompt-set IDs, run IDs, model revisions, gate flags, and scalar best-metric summaries only",
            "does not render prompt text, logits, activations, hidden states, tensors, top-token rows, metric arrays, W&B internals, or model weights",
            "does not validate SNO, topology recovery, behavior alignment, arithmetic mechanisms, H1/H2, intervention readiness, or production readiness",
        ],
    }


def format_float(value: Any) -> str:
    if isinstance(value, int | float) and not isinstance(value, bool):
        return f"{value:.6f}"
    return ""


def render_markdown(comparison: dict[str, Any]) -> str:
    lines = [
        "# Pythia Family Smoke Comparison",
        "",
        "## Claim Classification",
        "",
        f"`{comparison['claim_classification']}`",
        "",
        "## Evidence Class",
        "",
        f"`{comparison['evidence_class']}`",
        "",
        "## Family Summary",
        "",
        f"- Model count: `{comparison['model_count']}`",
        f"- Family pattern passed: `{str(comparison['family_pattern_passed']).lower()}`",
        "- Raw payload content rendered: `false`",
        "",
        "## Model Summary",
        "",
        "| Model | Revision | Reports | Positives Passed | Controls Failed | Suite Summaries | Suite Pass | Pattern Pass |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- | --- |",
    ]
    for summary in comparison["model_summaries"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(summary["model_key"]),
                    str(summary["revision"]),
                    str(summary["structure_recovery_report_count"]),
                    str(summary["positive_pass_count"]),
                    str(summary["control_fail_count"]),
                    str(summary["smoke_suite_summary_count"]),
                    str(summary["all_smoke_suites_passed"]).lower(),
                    str(summary["expected_split_pattern_passed"]).lower(),
                ]
            )
            + " |"
        )
    lines.extend(
        [
            "",
            "## Prompt-Set Rows",
            "",
            "| Model | Prompt Set | Role | Observed Gate | Expected Gate | Match | Best Layer | Metric | Spearman | Percentile | p_upper |",
            "| --- | --- | --- | --- | --- | --- | ---: | --- | ---: | ---: | ---: |",
        ]
    )
    for summary in comparison["model_summaries"]:
        for row in summary["rows"]:
            metric = row.get("best_metric") or {}
            lines.append(
                "| "
                + " | ".join(
                    [
                        str(summary["model_key"]),
                        str(row["prompt_set_id"]),
                        str(row["role"]),
                        str(row["observed_gate_passed"]).lower(),
                        str(row["expected_gate_passed"]).lower(),
                        str(row["matched_expectation"]).lower(),
                        str(metric.get("layer_index", "")),
                        str(metric.get("metric", "")),
                        format_float(metric.get("observed_spearman")),
                        format_float(metric.get("permutation_percentile")),
                        format_float(metric.get("p_upper")),
                    ]
                )
                + " |"
            )
    lines.extend(["", "## Limitations", ""])
    lines.extend([f"- {limitation}" for limitation in comparison["limitations"]])
    lines.append("")
    return "\n".join(lines)


def write_comparison_package(comparison: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "comparison.json"
    markdown_path = output_dir / "comparison.md"
    write_json(json_path, comparison)
    markdown_path.write_text(render_markdown(comparison))
    return {"json": str(json_path), "markdown": str(markdown_path)}


def load_comparison_package(report_dir: Path) -> tuple[dict[str, Any], str]:
    json_path = report_dir / "comparison.json"
    markdown_path = report_dir / "comparison.md"
    if not json_path.exists():
        raise ValueError(f"missing comparison.json in {report_dir}")
    if not markdown_path.exists():
        raise ValueError(f"missing comparison.md in {report_dir}")
    return read_json(json_path), markdown_path.read_text()


def validate_comparison_package(report_dir: Path) -> dict[str, Any]:
    comparison, markdown = load_comparison_package(report_dir)
    errors: list[str] = []
    if comparison.get("schema_version") != COMPARISON_SCHEMA_VERSION:
        errors.append("invalid_comparison_schema_version")
    if comparison.get("evidence_class") != COMPARISON_EVIDENCE_CLASS:
        errors.append("invalid_evidence_class")
    if comparison.get("claim_classification") != COMPARISON_CLAIM_CLASSIFICATION:
        errors.append("invalid_claim_classification")
    if comparison.get("raw_payload_content_rendered") is not False:
        errors.append("raw_payload_content_rendered_not_false")
    model_summaries = [item for item in comparison.get("model_summaries", []) if isinstance(item, dict)]
    if not model_summaries:
        errors.append("missing_model_summaries")
    for summary in model_summaries:
        if summary.get("structure_recovery_report_count") != len(EXPECTED_PROMPT_SETS):
            errors.append(f"missing_expected_structure_reports:{summary.get('model_key')}")
        if summary.get("all_expected_reports_present") is not True:
            errors.append(f"expected_reports_not_present:{summary.get('model_key')}")
        if summary.get("expected_split_pattern_passed") is not True:
            errors.append(f"expected_split_pattern_failed:{summary.get('model_key')}")
        if summary.get("all_smoke_suites_passed") is not True:
            errors.append(f"smoke_suite_failed_or_missing:{summary.get('model_key')}")
        for row in summary.get("rows", []):
            if isinstance(row, dict) and row.get("prompt_text_persisted") is not False and row.get("present") is True:
                errors.append(f"prompt_text_persisted:{summary.get('model_key')}:{row.get('prompt_set_id')}")
    required_markdown = [
        "# Pythia Family Smoke Comparison",
        "## Claim Classification",
        "## Evidence Class",
        "## Model Summary",
        "## Prompt-Set Rows",
        "## Limitations",
    ]
    missing_markdown = [text for text in required_markdown if text not in markdown]
    if missing_markdown:
        errors.append("missing_required_markdown_sections")
    lower_markdown = markdown.lower()
    prohibited_present = [text for text in PROHIBITED_RENDERED_SUBSTRINGS if text in lower_markdown]
    if prohibited_present:
        errors.append("prohibited_raw_or_claim_text_present")
    return {
        "schema_version": COMPARISON_VALIDATION_SCHEMA_VERSION,
        "evidence_class": COMPARISON_VALIDATION_EVIDENCE_CLASS,
        "claim_classification": COMPARISON_VALIDATION_CLAIM_CLASSIFICATION,
        "report_dir": str(report_dir),
        "valid": not errors,
        "errors": sorted(set(errors)),
        "model_count": len(model_summaries),
        "prohibited_substrings_present": prohibited_present,
        "limitations": [
            "comparison package validation checks metadata package completeness, expected smoke split behavior, and obvious raw-payload leak markers only",
            "does not validate SNO, topology recovery, behavior alignment, arithmetic mechanisms, H1/H2, intervention readiness, or production readiness",
        ],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Build a metadata-only Pythia family smoke comparison package.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--index", required=True, type=Path, help="Path to a metadata-only lab_index.json file.")
    parser.add_argument("--model-key", action="append", default=[], help="Model key to include; defaults to current Pythia family scale candidates.")
    parser.add_argument("--output-dir", required=True, type=Path, help="Output directory outside Git for comparison.json and comparison.md.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    output_dir = Path(args.output_dir).resolve()
    assert_path_outside_repo(output_dir, repo_root)
    comparison = build_comparison(read_json(Path(args.index)), model_keys=args.model_key or None)
    paths = write_comparison_package(comparison, output_dir)
    validation = validate_comparison_package(output_dir)
    print(
        json.dumps(
            {
                "schema_version": "sno.pythia_family_smoke_comparison_write.v0",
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
    parser = argparse.ArgumentParser(description="Validate a metadata-only Pythia family smoke comparison package.")
    parser.add_argument("--report-dir", required=True, type=Path)
    report = validate_comparison_package(Path(parser.parse_args(argv).report_dir).resolve())
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
