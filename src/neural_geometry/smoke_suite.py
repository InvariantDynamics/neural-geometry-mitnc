from __future__ import annotations

import argparse
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.model_registry import DEFAULT_REGISTRY_ID, load_model_spec


def utc_timestamp() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds").replace("+00:00", "Z")


def default_run_root() -> Path:
    lab_root = Path(os.environ.get("NG_LAB_ROOT", Path.home() / "Research" / "neural-geometry-lab")).expanduser()
    return Path(os.environ.get("NG_RUN_ROOT", lab_root / "runs")).expanduser()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise ValueError(f"expected JSON object at {path}")
    return payload


def validate_expected_layer_indices(value: Any, *, context: str) -> list[int]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{context} expected_layer_indices must be a non-empty list")
    if any(not isinstance(layer, int) or isinstance(layer, bool) or layer < 0 for layer in value):
        raise ValueError(f"{context} expected_layer_indices must contain non-negative integers")
    if len(set(value)) != len(value):
        raise ValueError(f"{context} expected_layer_indices must be unique")
    if value != sorted(value):
        raise ValueError(f"{context} expected_layer_indices must be sorted")
    return value


PROHIBITED_SUITE_SPEC_FIELDS = {
    "prompt",
    "prompts",
    "prompt_text",
    "prompt_texts",
    "activation",
    "activations",
    "hidden_states",
}


def load_suite_spec(path: Path) -> dict[str, Any]:
    spec = load_json(path)
    if spec.get("schema_version") != "sno.smoke_suite_spec.v0":
        raise ValueError(f"unsupported smoke suite spec schema at {path}: {spec.get('schema_version')!r}")
    prohibited_top_level = sorted(PROHIBITED_SUITE_SPEC_FIELDS & set(spec))
    if prohibited_top_level:
        raise ValueError(f"smoke suite spec {path} must not embed prompt text or activation payload fields: {prohibited_top_level}")
    required = {"suite_id", "evidence_class", "report_kind", "expected", "pairs"}
    missing_top_level = sorted(required - set(spec))
    if missing_top_level:
        raise ValueError(f"smoke suite spec {path} is missing fields: {missing_top_level}")
    if not isinstance(spec["suite_id"], str) or not spec["suite_id"]:
        raise ValueError(f"smoke suite spec {path} has invalid suite_id: {spec['suite_id']!r}")
    if spec["evidence_class"] != "EXPLORATORY_SMOKE_SUITE_SPEC":
        raise ValueError(f"unsupported smoke suite evidence_class at {path}: {spec['evidence_class']!r}")
    if spec.get("report_kind") != "structure_recovery_report":
        raise ValueError(f"unsupported smoke suite report_kind at {path}: {spec.get('report_kind')!r}")
    if spec.get("expected") != "positive_passes_control_fails":
        raise ValueError(f"unsupported smoke suite expectation at {path}: {spec.get('expected')!r}")
    pairs = spec.get("pairs")
    if not isinstance(pairs, list) or not pairs:
        raise ValueError(f"smoke suite spec {path} must define at least one pair")
    required_pair_fields = {
        "pair_id",
        "model_key",
        "model_id",
        "positive_prompt_set_id",
        "control_prompt_set_id",
        "expected_layer_indices",
    }
    seen_pair_ids: set[str] = set()
    for item in pairs:
        if not isinstance(item, dict):
            raise ValueError(f"smoke suite spec {path} has invalid pair: {item!r}")
        prohibited_pair_fields = sorted(PROHIBITED_SUITE_SPEC_FIELDS & set(item))
        if prohibited_pair_fields:
            raise ValueError(f"smoke suite spec {path} pair must not embed prompt text or activation payload fields: {prohibited_pair_fields}")
        missing = sorted(required_pair_fields - set(item))
        if missing:
            raise ValueError(f"smoke suite spec {path} pair is missing fields: {missing}")
        pair_id = item["pair_id"]
        if not isinstance(pair_id, str) or not pair_id:
            raise ValueError(f"smoke suite spec {path} has invalid pair_id: {pair_id!r}")
        if pair_id in seen_pair_ids:
            raise ValueError(f"smoke suite spec {path} has duplicate pair_id: {pair_id}")
        seen_pair_ids.add(pair_id)
        for field in ("model_key", "model_id", "positive_prompt_set_id", "control_prompt_set_id"):
            if not isinstance(item[field], str) or not item[field]:
                raise ValueError(f"smoke suite spec {path} pair {pair_id} has invalid {field}: {item[field]!r}")
        item["expected_layer_indices"] = validate_expected_layer_indices(
            item["expected_layer_indices"], context=f"smoke suite spec {path} pair {pair_id}"
        )
        if item["positive_prompt_set_id"] == item["control_prompt_set_id"]:
            raise ValueError(f"smoke suite spec {path} pair {pair_id} must use distinct positive and control prompt sets")
    return spec


def validate_suite_spec(path: Path) -> dict[str, Any]:
    spec = load_suite_spec(path)
    return {
        "schema_version": "sno.smoke_suite_spec_validation.v0",
        "suite_spec_path": str(path),
        "suite_spec_sha256": sha256_file(path),
        "suite_id": spec["suite_id"],
        "evidence_class": spec["evidence_class"],
        "report_kind": spec["report_kind"],
        "expected": spec["expected"],
        "pair_count": len(spec["pairs"]),
        "valid": True,
        "limitations": [
            "smoke suite spec validation only; not model evidence",
            "validates the suite selection contract without reading run artifacts or recomputing activations",
            "does not validate Projection Shadow, topology recovery, steering, H1, or H2 claims",
        ],
    }


def build_letters_multitemplate_smoke_suite_spec(
    *,
    repo_root: Path,
    model_key: str,
    registry_id: str = DEFAULT_REGISTRY_ID,
) -> dict[str, Any]:
    model = load_model_spec(repo_root, model_key, registry_id)
    if model.interface != "causal_lm" or model.runner != "auto_model_for_causal_lm" or model.requires_auth:
        raise ValueError(
            f"model {model_key!r} is not compatible with the current AutoModelForCausalLM smoke-suite builder"
        )
    title_key = model_key.replace("_", " ").upper()
    return {
        "schema_version": "sno.smoke_suite_spec.v0",
        "suite_id": f"letters_multitemplate_{model_key}_v0_local",
        "evidence_class": "EXPLORATORY_SMOKE_SUITE_SPEC",
        "description": (
            "Local exploratory smoke suite for grouped multi-template A-L letter interval structure recovery "
            f"against shuffled-label controls on {title_key}."
        ),
        "report_kind": "structure_recovery_report",
        "expected": "positive_passes_control_fails",
        "pairs": [
            {
                "pair_id": f"{model_key}_letters_multitemplate_v0",
                "model_key": model.model_key,
                "model_id": model.model_id,
                "expected_layer_indices": model.default_layer_indices,
                "positive_prompt_set_id": "letters_multitemplate_v0",
                "control_prompt_set_id": "letters_multitemplate_shuffled_labels_v0",
            }
        ],
        "limitations": [
            "exploratory smoke suite specification only; not a validated benchmark",
            "generated from pinned model registry metadata without running model inference",
            "selects existing local structure recovery reports from NG_RUN_ROOT",
            "requires matching layer_indices in selected smoke run manifests and reports",
            "does not recompute model activations",
            "does not validate Projection Shadow, topology recovery, steering, H1, or H2 claims",
        ],
    }


def structure_report_path_from_manifest(manifest_path: Path) -> Path | None:
    manifest = load_json(manifest_path)
    artifact_paths = manifest.get("artifact_paths", {})
    report_path = artifact_paths.get("structure_recovery_report") if isinstance(artifact_paths, dict) else None
    if not report_path:
        return None
    return Path(report_path)


def find_latest_structure_report(
    *,
    run_root: Path,
    model_id: str,
    prompt_set_id: str,
    model_key: str | None = None,
    expected_layer_indices: list[int] | None = None,
) -> Path:
    if not run_root.exists():
        raise FileNotFoundError(f"run root does not exist: {run_root}")
    candidates: list[tuple[str, str, Path]] = []
    for run_dir in run_root.iterdir():
        manifest_path = run_dir / "manifest.json"
        if not manifest_path.is_file():
            continue
        manifest = load_json(manifest_path)
        if manifest.get("model_id") != model_id or manifest.get("prompt_set_id") != prompt_set_id:
            continue
        if model_key is not None and manifest.get("model_key") != model_key:
            continue
        if expected_layer_indices is not None and manifest.get("layer_indices") != expected_layer_indices:
            continue
        report_path = structure_report_path_from_manifest(manifest_path)
        if report_path is None or not report_path.is_file():
            continue
        candidates.append((str(manifest.get("created_at", "")), str(manifest.get("run_id", run_dir.name)), report_path))
    if not candidates:
        raise FileNotFoundError(
            f"no structure recovery report under {run_root} for model_id={model_id!r}, prompt_set_id={prompt_set_id!r}, "
            + f"expected_layer_indices={expected_layer_indices!r}"
        )
    return max(candidates, key=lambda item: (item[0], item[1]))[2]


def best_metric(report: dict[str, Any]) -> dict[str, Any]:
    candidates: list[dict[str, Any]] = []
    for layer in report.get("layers", []):
        layer_index = layer["layer_index"]
        for metric_name, score in layer.get("metrics", {}).items():
            candidates.append(
                {
                    "layer_index": layer_index,
                    "metric": metric_name,
                    "observed_spearman": score["observed_spearman"],
                    "permutation_percentile": score["permutation_percentile"],
                    "p_upper": score["p_upper"],
                    "passed_exploratory_gate": score["passed_exploratory_gate"],
                }
            )
    if not candidates:
        raise ValueError(f"structure report {report.get('run_id', '<unknown>')} has no metric candidates")
    return max(
        candidates,
        key=lambda item: (
            bool(item["passed_exploratory_gate"]),
            float(item["observed_spearman"]),
            float(item["permutation_percentile"]),
        ),
    )


def summarize_report(path: Path) -> dict[str, Any]:
    report = load_json(path)
    gate = report.get("exploratory_gate", {})
    layer_indices = [layer["layer_index"] for layer in report.get("layers", [])]
    return {
        "path": str(path),
        "run_id": report["run_id"],
        "model_id": report["model_id"],
        "model_revision": report["model_revision"],
        "prompt_set_id": report["prompt_set_id"],
        "prompt_set_sha256": report["prompt_set_sha256"],
        "concept_family": report["concept_family"],
        "ground_truth_topology": report["ground_truth_topology"],
        "aggregation": report.get("aggregation"),
        "layer_indices": layer_indices,
        "distance_unit_count": len(report.get("distance_unit_ids", report.get("prompt_ids", []))),
        "prompt_text_persisted": bool(report.get("prompt_text_persisted")),
        "exploratory_gate_passed": bool(gate.get("passed")),
        "best_metric": best_metric(report),
    }


def summarize_expected_split(positive_path: Path, control_path: Path) -> dict[str, Any]:
    positive = summarize_report(positive_path)
    control = summarize_report(control_path)
    same_model = (
        positive["model_id"] == control["model_id"]
        and positive["model_revision"] == control["model_revision"]
    )
    expected_split_passed = same_model and positive["exploratory_gate_passed"] and not control["exploratory_gate_passed"]
    return {
        "schema_version": "sno.smoke_expected_split.v0",
        "expected": "positive_passes_control_fails",
        "passed": expected_split_passed,
        "same_model": same_model,
        "positive": positive,
        "control": control,
        "limitations": [
            "suite split summary only; not a validated benchmark",
            "reads existing structure recovery reports and does not recompute model activations",
            "does not validate Projection Shadow, topology recovery, steering, H1, or H2 claims",
        ],
    }


def summarize_expected_split_with_layer_policy(
    positive_path: Path,
    control_path: Path,
    expected_layer_indices: list[int],
) -> dict[str, Any]:
    expected_layer_indices = validate_expected_layer_indices(expected_layer_indices, context="expected split")
    summary = summarize_expected_split(positive_path, control_path)
    positive_layers = summary["positive"]["layer_indices"]
    control_layers = summary["control"]["layer_indices"]
    if positive_layers != expected_layer_indices:
        raise ValueError(
            f"positive report layer_indices do not match expected_layer_indices: {positive_layers!r} != {expected_layer_indices!r}"
        )
    if control_layers != expected_layer_indices:
        raise ValueError(
            f"control report layer_indices do not match expected_layer_indices: {control_layers!r} != {expected_layer_indices!r}"
        )
    summary["expected_layer_indices"] = expected_layer_indices
    summary["layer_policy_matched"] = True
    return summary


def build_suite_summary(pairs: list[tuple[Path, Path]], suite_id: str, created_at: str | None = None) -> dict[str, Any]:
    pair_reports = [summarize_expected_split(positive, control) for positive, control in pairs]
    return {
        "schema_version": "sno.smoke_suite_summary.v0",
        "suite_id": suite_id,
        "created_at": created_at or utc_timestamp(),
        "evidence_class": "EXPLORATORY_SMOKE_SUITE_SUMMARY",
        "pair_count": len(pair_reports),
        "passed": all(item["passed"] for item in pair_reports),
        "pairs": pair_reports,
        "limitations": [
            "suite summary only; not a validated benchmark",
            "requires precomputed structure recovery reports",
            "does not persist raw activations or prompt text",
            "does not validate Projection Shadow, topology recovery, steering, H1, or H2 claims",
        ],
    }


def build_suite_summary_from_spec(spec_path: Path, run_root: Path, created_at: str | None = None) -> dict[str, Any]:
    spec = load_suite_spec(spec_path)
    pair_reports: list[dict[str, Any]] = []
    for item in spec["pairs"]:
        expected_layer_indices = validate_expected_layer_indices(
            item["expected_layer_indices"], context=f"smoke suite spec {spec_path} pair {item['pair_id']}"
        )
        positive = find_latest_structure_report(
            run_root=run_root,
            model_key=item["model_key"],
            model_id=item["model_id"],
            prompt_set_id=item["positive_prompt_set_id"],
            expected_layer_indices=expected_layer_indices,
        )
        control = find_latest_structure_report(
            run_root=run_root,
            model_key=item["model_key"],
            model_id=item["model_id"],
            prompt_set_id=item["control_prompt_set_id"],
            expected_layer_indices=expected_layer_indices,
        )
        pair_summary = summarize_expected_split_with_layer_policy(positive, control, expected_layer_indices)
        pair_summary["pair_id"] = item["pair_id"]
        pair_summary["model_key"] = item["model_key"]
        pair_reports.append(pair_summary)
    summary = {
        "schema_version": "sno.smoke_suite_summary.v0",
        "suite_id": spec["suite_id"],
        "created_at": created_at or utc_timestamp(),
        "evidence_class": "EXPLORATORY_SMOKE_SUITE_SUMMARY",
        "pair_count": len(pair_reports),
        "passed": all(item["passed"] for item in pair_reports),
        "pairs": pair_reports,
        "limitations": [
            "suite summary only; not a validated benchmark",
            "requires precomputed structure recovery reports",
            "enforces smoke-suite expected layer policy without recomputing model activations",
            "does not persist raw activations or prompt text",
            "does not validate Projection Shadow, topology recovery, steering, H1, or H2 claims",
        ],
    }
    summary["suite_spec"] = {
        "path": str(spec_path),
        "sha256": sha256_file(spec_path),
        "schema_version": spec["schema_version"],
        "evidence_class": spec["evidence_class"],
        "expected": spec["expected"],
        "report_kind": spec["report_kind"],
    }
    return summary


def stable_smoke_suite_report_id(summary: dict[str, Any]) -> str:
    pair_keys = [
        {
            "pair_id": pair.get("pair_id"),
            "expected_layer_indices": pair.get("expected_layer_indices"),
            "positive_run_id": pair["positive"]["run_id"],
            "control_run_id": pair["control"]["run_id"],
            "passed": pair["passed"],
        }
        for pair in summary["pairs"]
    ]
    payload = json.dumps([summary["suite_id"], summary["pair_count"], summary["passed"], pair_keys], separators=(",", ":"), sort_keys=True)
    return f"smoke_suite_report_package_{hashlib.sha256(payload.encode('utf-8')).hexdigest()[:16]}"


def build_smoke_suite_report_package(summary: dict[str, Any]) -> dict[str, Any]:
    return {
        "schema_version": "sno.report_package.v0",
        "report_package_id": stable_smoke_suite_report_id(summary),
        "report_kind": "exploratory_smoke_suite",
        "title": "Exploratory Structure-Recovery Smoke Suite Report",
        "evidence_class": "EXPLORATORY_SMOKE_SUITE_SUMMARY",
        "claim_classification": "exploratory_smoke_suite_only",
        "source_summary": summary,
        "reproducibility": {
            "command": "uv run ng-smoke-suite-report-package",
            "input_summary_schema": summary.get("schema_version"),
            "suite_spec": summary.get("suite_spec"),
        },
        "failure_taxonomy": {
            "positive_smoke_failed": "expected positive prompt-set structure recovery did not pass its exploratory gate",
            "control_smoke_passed": "shuffled-label control passed its exploratory gate when it should fail",
            "layer_policy_mismatch": "positive or control structure-recovery report used layers that do not match the smoke suite spec",
            "model_mismatch": "positive and control reports were produced by different model revisions",
            "prompt_text_persisted": "a source structure-recovery report persisted raw prompt text",
            "report_generation_failed": "report package could not be rendered from the machine-readable smoke suite summary",
        },
        "limitations": [
            "exploratory smoke suite report package only; not a validated benchmark",
            "packages precomputed structure-recovery smoke summaries and does not recompute model activations",
            "positive/control split checks plumbing behavior, not scientific validity",
            "does not validate Projection Shadow, topology recovery, steering, H1, or H2 claims",
            *summary.get("limitations", []),
        ],
    }


def render_smoke_suite_report_markdown(package: dict[str, Any]) -> str:
    summary = package["source_summary"]
    lines = [
        f"# {package['title']}",
        "",
        "## Claim Classification",
        "",
        package["claim_classification"],
        "",
        "## Evidence Class",
        "",
        package["evidence_class"],
        "",
        "## Gate",
        "",
        f"- Suite: `{summary['suite_id']}`",
        f"- Passed: `{str(summary['passed']).lower()}`",
        f"- Pair Count: `{summary['pair_count']}`",
        "",
        "## Pairs",
        "",
        "| Pair | Model | Expected Layers | Positive Prompt Set | Positive Layers | Positive Gate | Control Prompt Set | Control Layers | Control Gate | Split Passed | Positive Best Metric | Control Best Metric |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for index, pair in enumerate(summary["pairs"], start=1):
        pair_id = pair.get("pair_id", f"pair_{index}")
        model = pair.get("model_key") or pair["positive"]["model_id"]
        positive_metric = pair["positive"]["best_metric"]
        control_metric = pair["control"]["best_metric"]
        row = [
            str(pair_id),
            str(model),
            str(pair.get("expected_layer_indices", "not_declared")),
            str(pair["positive"]["prompt_set_id"]),
            str(pair["positive"].get("layer_indices")),
            str(pair["positive"]["exploratory_gate_passed"]).lower(),
            str(pair["control"]["prompt_set_id"]),
            str(pair["control"].get("layer_indices")),
            str(pair["control"]["exploratory_gate_passed"]).lower(),
            str(pair["passed"]).lower(),
            f"layer {positive_metric['layer_index']} {positive_metric['metric']} rho={positive_metric['observed_spearman']:.6f} pct={positive_metric['permutation_percentile']:.6f}",
            f"layer {control_metric['layer_index']} {control_metric['metric']} rho={control_metric['observed_spearman']:.6f} pct={control_metric['permutation_percentile']:.6f}",
        ]
        lines.append(f"| {' | '.join(row)} |")
    lines.extend(["", "## Failure Taxonomy", ""])
    for name, description in package["failure_taxonomy"].items():
        lines.append(f"- `{name}`: {description}")
    lines.extend(
        [
            "",
            "## Reproducibility",
            "",
            f"- Command: `{package['reproducibility']['command']}`",
            f"- Input Summary Schema: `{package['reproducibility']['input_summary_schema']}`",
            "",
            "## Limitations",
            "",
        ]
    )
    for limitation in package["limitations"]:
        lines.append(f"- {limitation}")
    lines.append("")
    return "\n".join(lines)


def write_smoke_suite_report_package(package: dict[str, Any], output_dir: Path) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    json_path = output_dir / "report.json"
    markdown_path = output_dir / "report.md"
    json_path.write_text(json.dumps(package, indent=2, sort_keys=True) + "\n")
    markdown_path.write_text(render_smoke_suite_report_markdown(package))
    return {"json": str(json_path), "markdown": str(markdown_path)}


def load_smoke_suite_report_package(report_dir: Path) -> tuple[dict[str, Any], str]:
    json_path = report_dir / "report.json"
    markdown_path = report_dir / "report.md"
    if not json_path.exists():
        raise ValueError(f"missing report.json in {report_dir}")
    if not markdown_path.exists():
        raise ValueError(f"missing report.md in {report_dir}")
    package = json.loads(json_path.read_text())
    if not isinstance(package, dict):
        raise ValueError("report.json must contain a JSON object")
    return package, markdown_path.read_text()


def validate_smoke_suite_report_package(report_dir: Path) -> dict[str, Any]:
    package, markdown = load_smoke_suite_report_package(report_dir)
    if package.get("schema_version") != "sno.report_package.v0":
        raise ValueError("report package schema_version must be sno.report_package.v0")
    if package.get("report_kind") != "exploratory_smoke_suite":
        raise ValueError("report package report_kind must be exploratory_smoke_suite")
    if package.get("evidence_class") != "EXPLORATORY_SMOKE_SUITE_SUMMARY":
        raise ValueError("report package evidence_class must be EXPLORATORY_SMOKE_SUITE_SUMMARY")
    if package.get("claim_classification") != "exploratory_smoke_suite_only":
        raise ValueError("report package claim_classification must be exploratory_smoke_suite_only")
    summary = package.get("source_summary")
    if not isinstance(summary, dict):
        raise ValueError("report package source_summary must be an object")
    if summary.get("schema_version") != "sno.smoke_suite_summary.v0":
        raise ValueError("source_summary schema_version must be sno.smoke_suite_summary.v0")
    if summary.get("evidence_class") != "EXPLORATORY_SMOKE_SUITE_SUMMARY":
        raise ValueError("source_summary evidence_class must be EXPLORATORY_SMOKE_SUITE_SUMMARY")
    if summary.get("passed") is not True:
        raise ValueError("source_summary must have passed=true")
    pairs = summary.get("pairs")
    if not isinstance(pairs, list) or not pairs:
        raise ValueError("source_summary.pairs must be a non-empty list")
    if summary.get("pair_count") != len(pairs):
        raise ValueError("source_summary.pair_count must match pairs length")
    for index, pair in enumerate(pairs, start=1):
        if not isinstance(pair, dict):
            raise ValueError("source_summary.pairs must contain objects")
        if pair.get("same_model") is not True:
            raise ValueError(f"pair {index} must use the same model revision")
        if pair.get("passed") is not True:
            raise ValueError(f"pair {index} did not pass the expected split")
        positive = pair.get("positive")
        control = pair.get("control")
        if not isinstance(positive, dict) or not isinstance(control, dict):
            raise ValueError(f"pair {index} must include positive and control summaries")
        if positive.get("prompt_text_persisted") is not False or control.get("prompt_text_persisted") is not False:
            raise ValueError(f"pair {index} must not persist raw prompt text")
        if "expected_layer_indices" not in pair:
            raise ValueError(f"pair {index} must declare expected_layer_indices")
        expected_layer_indices = validate_expected_layer_indices(
            pair["expected_layer_indices"], context=f"source_summary pair {index}"
        )
        if pair.get("layer_policy_matched") is not True:
            raise ValueError(f"pair {index} must declare layer_policy_matched=true")
        if positive.get("layer_indices") != expected_layer_indices:
            raise ValueError(f"pair {index} positive layer_indices do not match expected layer policy")
        if control.get("layer_indices") != expected_layer_indices:
            raise ValueError(f"pair {index} control layer_indices do not match expected layer policy")
        if positive.get("exploratory_gate_passed") is not True:
            raise ValueError(f"pair {index} positive smoke report must pass")
        if control.get("exploratory_gate_passed") is not False:
            raise ValueError(f"pair {index} control smoke report must fail")
    required_sections = [
        "## Gate",
        "## Pairs",
        "## Failure Taxonomy",
        "## Reproducibility",
        "## Limitations",
    ]
    for section in required_sections:
        if section not in markdown:
            raise ValueError(f"report.md is missing section: {section}")
    if "| Pair | Model | Expected Layers | Positive Prompt Set | Positive Layers | Positive Gate | Control Prompt Set | Control Layers | Control Gate | Split Passed | Positive Best Metric | Control Best Metric |" not in markdown:
        raise ValueError("report.md must include a smoke suite pair table")
    for limitation in package.get("limitations", []):
        if not isinstance(limitation, str) or not limitation:
            raise ValueError("report package limitations must be non-empty strings")
        if limitation not in markdown:
            raise ValueError(f"report.md is missing limitation: {limitation}")
    return {
        "schema_version": "sno.smoke_suite_report_package_validation.v0",
        "report_dir": str(report_dir),
        "report_package_id": package.get("report_package_id"),
        "pair_count": len(pairs),
        "valid": True,
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize expected positive/control smoke splits from existing reports.")
    parser.add_argument("--suite-id", default="local_smoke_suite")
    parser.add_argument("--suite-spec", help="Versioned smoke suite spec JSON. Discovers matching reports under --run-root.")
    parser.add_argument("--run-root", help="Run root used with --suite-spec. Defaults to NG_RUN_ROOT.")
    parser.add_argument(
        "--pair",
        nargs=2,
        action="append",
        metavar=("POSITIVE_REPORT", "CONTROL_REPORT"),
        help="Expected split pair: positive structure report followed by shuffled-control structure report.",
    )
    parser.add_argument("--output", help="Optional JSON output path. If omitted, writes JSON to stdout.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.suite_spec and args.pair:
        raise SystemExit("use either --suite-spec or --pair, not both")
    if args.suite_spec:
        run_root = Path(args.run_root).expanduser() if args.run_root else default_run_root()
        payload = build_suite_summary_from_spec(Path(args.suite_spec), run_root=run_root)
    else:
        if not args.pair:
            raise SystemExit("either --suite-spec or at least one --pair is required")
        pairs = [(Path(positive), Path(control)) for positive, control in args.pair]
        payload = build_suite_summary(pairs=pairs, suite_id=args.suite_id)
    if args.output:
        write_json(Path(args.output), payload)
    else:
        print(json.dumps(payload, indent=2, sort_keys=True))


def validate_suite_spec_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate a versioned exploratory smoke suite spec JSON.")
    parser.add_argument("--suite-spec", required=True, help="Path to a smoke suite spec JSON file.")
    report = validate_suite_spec(Path(parser.parse_args(argv).suite_spec))
    emit_validation_result(report)


def build_suite_spec_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build a registry-derived exploratory letter smoke suite spec.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--model-key", required=True, help="Model key from the local model registry.")
    parser.add_argument("--model-registry", default=DEFAULT_REGISTRY_ID, help="Model registry ID.")
    parser.add_argument("--output", required=True, type=Path, help="Output smoke suite spec JSON path.")
    args = parser.parse_args(argv)
    spec = build_letters_multitemplate_smoke_suite_spec(
        repo_root=args.repo_root.resolve(),
        model_key=args.model_key,
        registry_id=args.model_registry,
    )
    write_json(args.output, spec)
    report = validate_suite_spec(args.output)
    print(json.dumps({"suite_spec": str(args.output), "validation": report}, indent=2, sort_keys=True))


def report_package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Render an exploratory smoke suite report package from a suite summary JSON.")
    parser.add_argument("--suite-summary", required=True, help="Path to a JSON file produced by ng-smoke-suite-summary.")
    parser.add_argument("--output-dir", required=True, help="Directory for report.json and report.md.")
    args = parser.parse_args(argv)
    summary = load_json(Path(args.suite_summary))
    package = build_smoke_suite_report_package(summary)
    paths = write_smoke_suite_report_package(package, Path(args.output_dir))
    print(json.dumps({"schema_version": "sno.smoke_suite_report_package_write.v0", "paths": paths}, indent=2, sort_keys=True))


def validate_report_package_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate an exploratory smoke suite report package directory.")
    parser.add_argument("--report-dir", required=True, help="Directory containing report.json and report.md.")
    report = validate_smoke_suite_report_package(Path(parser.parse_args(argv).report_dir))
    emit_validation_result(report)


if __name__ == "__main__":
    main()
