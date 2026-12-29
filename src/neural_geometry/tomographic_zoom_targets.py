from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from typing import Any

from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.smoke_gpt2 import assert_path_outside_repo, utc_timestamp
from neural_geometry.tomographic_scan import SCAN_READOUT_SCHEMA_VERSION, write_json


ZOOM_TARGETS_SCHEMA_VERSION = "sno.tomographic_zoom_targets.v0"
ZOOM_TARGETS_EVIDENCE_CLASS = "DIAGNOSTIC_ZOOM_TARGETS"
ZOOM_TARGETS_CLAIM_CLASSIFICATION = "tomographic_zoom_targets_not_model_evidence"


def _spearman(row: dict[str, Any]) -> float | None:
    value = (row.get("best_metric") or {}).get("observed_spearman")
    return float(value) if isinstance(value, int | float) else None


def _best_layer(row: dict[str, Any]) -> int | None:
    value = (row.get("best_metric") or {}).get("layer_index")
    return int(value) if isinstance(value, int) else None


def _best_metric_name(row: dict[str, Any]) -> str | None:
    value = (row.get("best_metric") or {}).get("metric")
    return value if isinstance(value, str) else None


def _panel_summary(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["prompt_set_id"])].append(row)
    summaries: dict[str, dict[str, Any]] = {}
    for panel, panel_rows in grouped.items():
        pass_rows = [row for row in panel_rows if row.get("exploratory_gate_passed") is True]
        values = [value for value in (_spearman(row) for row in pass_rows) if value is not None]
        layers = Counter(layer for layer in (_best_layer(row) for row in pass_rows) if layer is not None)
        metrics = Counter(metric for metric in (_best_metric_name(row) for row in pass_rows) if metric)
        summaries[panel] = {
            "prompt_set_id": panel,
            "role": panel_rows[0].get("role"),
            "panel_family": panel_rows[0].get("panel_family"),
            "model_count": len({row.get("model_key") for row in panel_rows}),
            "pass_count": len(pass_rows),
            "fail_count": len(panel_rows) - len(pass_rows),
            "all_models_passed": len(pass_rows) == len(panel_rows) and bool(panel_rows),
            "all_models_failed": not pass_rows and bool(panel_rows),
            "mean_passing_spearman": round(mean(values), 6) if values else None,
            "best_layer_counts": dict(sorted(layers.items())),
            "best_metric_counts": dict(sorted(metrics.items())),
        }
    return summaries


def _control_for(panel: str, summaries: dict[str, dict[str, Any]]) -> dict[str, Any] | None:
    candidates: list[str]
    if panel.endswith("_v0"):
        candidates = [panel.removesuffix("_v0") + "_shuffled_labels_v0"]
    else:
        candidates = [panel + "_shuffled_labels_v0"]
    if panel == "months_offset_addition_multitemplate_answered_v0":
        candidates.insert(0, "months_offset_addition_multitemplate_answered_shuffled_labels_v0")
    if panel == "months_offset_addition_multitemplate_choices_v0":
        candidates.insert(0, "months_offset_addition_multitemplate_choices_shuffled_labels_v0")
    for candidate in candidates:
        if candidate in summaries:
            return summaries[candidate]
    return None


def _target(
    *,
    target_id: str,
    priority: str,
    target_type: str,
    prompt_panels: list[str],
    model_keys: list[str],
    rationale: str,
    evidence: dict[str, Any],
    commands: list[str],
) -> dict[str, Any]:
    return {
        "zoom_target_id": target_id,
        "priority": priority,
        "target_type": target_type,
        "recommended_next_resolution": "Z2_REGIONAL_TOMOLOGY",
        "prompt_panels": prompt_panels,
        "models": model_keys,
        "rationale": rationale,
        "evidence": evidence,
        "recommended_commands": commands,
        "non_claims": [
            "not SNO validation",
            "not topology recovery evidence",
            "not arithmetic mechanism evidence",
            "not behavior-alignment evidence",
            "not steering or control evidence",
        ],
    }


def _layer_sweep_command(models: list[str], panels: list[str]) -> str:
    return (
        "for model in "
        + " ".join(models)
        + "; do for panel in "
        + " ".join(panels)
        + "; do uv run ng-smoke-gpt2 --model-key \"$model\" --prompt-set \"$panel\" "
        + "--layers <dense_layer_csv> --structure-report; done; done"
    )


def build_zoom_targets(*, readout: dict[str, Any]) -> dict[str, Any]:
    if readout.get("schema_version") != SCAN_READOUT_SCHEMA_VERSION:
        raise ValueError(f"unsupported readout schema: {readout.get('schema_version')!r}")
    rows = readout.get("rows")
    if not isinstance(rows, list) or not rows:
        raise ValueError("tomographic zoom target input readout must contain rows")
    model_keys = sorted({str(row["model_key"]) for row in rows})
    summaries = _panel_summary(rows)
    targets: list[dict[str, Any]] = []

    stable_panels: list[str] = []
    stable_evidence: dict[str, Any] = {}
    for panel, summary in sorted(summaries.items()):
        if summary["role"] != "known_geometry_positive" or not summary["all_models_passed"]:
            continue
        control = _control_for(panel, summaries)
        if control and control["all_models_failed"]:
            stable_panels.append(panel)
            stable_evidence[panel] = {"positive": summary, "control": control}
    if stable_panels:
        targets.append(
            _target(
                target_id="stable_known_geometry_landmarks_v0",
                priority="high",
                target_type="stable_landmark",
                prompt_panels=stable_panels,
                model_keys=model_keys,
                rationale="Known-geometry positive panels passed across every Pythia model while paired shuffled controls failed; use them as coarse atlas registration landmarks before denser tomology.",
                evidence=stable_evidence,
                commands=[_layer_sweep_command(model_keys, stable_panels)],
            )
        )

    upper = summaries.get("months_offset_addition_multitemplate_answered_v0")
    upper_control = summaries.get("months_offset_addition_multitemplate_answered_shuffled_labels_v0")
    if upper and upper_control and upper["all_models_passed"] and upper_control["all_models_failed"]:
        panels = [upper["prompt_set_id"], upper_control["prompt_set_id"]]
        targets.append(
            _target(
                target_id="answer_visible_identity_upper_bound_v0",
                priority="high",
                target_type="upper_bound_landmark",
                prompt_panels=panels,
                model_keys=model_keys,
                rationale="Answer-visible month-offset prompts pass across the full family while shuffled answer-visible controls fail; this is an upper-bound identity-geometry landmark, not evidence of hidden operation computation.",
                evidence={"positive": upper, "control": upper_control},
                commands=[_layer_sweep_command(model_keys, panels)],
            )
        )

    null_panels = [
        panel
        for panel in (
            "months_offset_addition_multitemplate_v0",
            "months_offset_addition_multitemplate_choices_v0",
        )
        if summaries.get(panel, {}).get("all_models_failed") is True
    ]
    if null_panels:
        controls = [panel.removesuffix("_v0") + "_shuffled_labels_v0" for panel in null_panels]
        targets.append(
            _target(
                target_id="operation_probe_null_boundary_v0",
                priority="high",
                target_type="systematic_null_region",
                prompt_panels=null_panels + [panel for panel in controls if panel in summaries],
                model_keys=model_keys,
                rationale="Pre-answer and answer-choice operation probes failed across the full family; preserve this as a negative-evidence boundary before designing narrower operation-aware probes.",
                evidence={panel: summaries[panel] for panel in null_panels + [panel for panel in controls if panel in summaries]},
                commands=[_layer_sweep_command(model_keys, null_panels)],
            )
        )

    scale_rows: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if row.get("exploratory_gate_passed") is True and _spearman(row) is not None:
            scale_rows[str(row["prompt_set_id"])].append(row)
    trend_evidence: dict[str, Any] = {}
    for panel, panel_rows in sorted(scale_rows.items()):
        if len(panel_rows) < 3:
            continue
        values = [_spearman(row) for row in panel_rows]
        assert all(value is not None for value in values)
        trend_evidence[panel] = {
            "min_passing_spearman": round(min(values), 6),
            "max_passing_spearman": round(max(values), 6),
            "range": round(max(values) - min(values), 6),
            "rows": [
                {
                    "model_key": row["model_key"],
                    "best_layer": _best_layer(row),
                    "best_metric": _best_metric_name(row),
                    "observed_spearman": round(float(_spearman(row) or 0.0), 6),
                }
                for row in panel_rows
            ],
        }
    if trend_evidence:
        targets.append(
            _target(
                target_id="model_scale_signature_trends_v0",
                priority="medium",
                target_type="scale_trend",
                prompt_panels=sorted(trend_evidence),
                model_keys=model_keys,
                rationale="Passing landmark panels show model-dependent Spearman and layer choices; summarize this before interpreting scale as emergence or collapse.",
                evidence=trend_evidence,
                commands=["uv run ng-tomographic-zoom-targets --readout <readout.json> --output <targets.json>"],
            )
        )

    layer_counts = Counter(layer for row in rows for layer in [_best_layer(row)] if layer is not None and row.get("exploratory_gate_passed") is True)
    if layer_counts:
        targets.append(
            _target(
                target_id="default_layer_policy_refinement_v0",
                priority="medium",
                target_type="layer_policy",
                prompt_panels=sorted(scale_rows),
                model_keys=model_keys,
                rationale="Best passing layers vary across models and panels under midpoint/final defaults; Z2 should use denser layer sweeps on selected landmarks before atlas claims.",
                evidence={"best_layer_counts": dict(sorted(layer_counts.items()))},
                commands=[_layer_sweep_command(["pythia410m", "pythia2_8b", "pythia12b"], stable_panels or sorted(scale_rows))],
            )
        )

    priority_rank = {"high": 0, "medium": 1, "low": 2}
    targets = sorted(targets, key=lambda target: (priority_rank[target["priority"]], target["zoom_target_id"]))
    return {
        "schema_version": ZOOM_TARGETS_SCHEMA_VERSION,
        "created_at": utc_timestamp(),
        "source_scan_id": readout.get("scan_id"),
        "source_readout_schema_version": readout.get("schema_version"),
        "evidence_class": ZOOM_TARGETS_EVIDENCE_CLASS,
        "claim_classification": ZOOM_TARGETS_CLAIM_CLASSIFICATION,
        "planned_observer_frame_count": readout.get("planned_observer_frame_count"),
        "observed_frame_count": readout.get("observed_frame_count"),
        "missing_frame_count": readout.get("missing_frame_count"),
        "exploratory_gate_pass_count": readout.get("exploratory_gate_pass_count"),
        "exploratory_gate_fail_count": readout.get("exploratory_gate_fail_count"),
        "model_keys": model_keys,
        "panel_summaries": dict(sorted(summaries.items())),
        "target_count": len(targets),
        "targets": targets,
        "decision_rule": "Rank all-model positive/control-separated landmarks and systematic null regions before scale/layer refinement targets.",
        "limitations": [
            "zoom target report is metadata-only and diagnostic; it is not model evidence or benchmark evidence",
            "does not validate SNO, topology recovery, global locality, behavior alignment, arithmetic mechanisms, steering, or production readiness",
            "answer-visible upper-bound passes are identity-geometry landmarks, not hidden operation-computation evidence",
            "operation-probe failures are negative diagnostic boundaries, not proof that no operation geometry exists",
        ],
    }


def validate_zoom_targets(report: dict[str, Any]) -> dict[str, Any]:
    if report.get("schema_version") != ZOOM_TARGETS_SCHEMA_VERSION:
        raise ValueError("unsupported tomographic zoom-target schema")
    if report.get("evidence_class") != ZOOM_TARGETS_EVIDENCE_CLASS:
        raise ValueError("invalid zoom-target evidence_class")
    if report.get("claim_classification") != ZOOM_TARGETS_CLAIM_CLASSIFICATION:
        raise ValueError("invalid zoom-target claim_classification")
    if report.get("missing_frame_count") != 0:
        raise ValueError("zoom-target report requires complete scan readout with missing_frame_count=0")
    targets = report.get("targets")
    if not isinstance(targets, list) or not targets:
        raise ValueError("zoom-target report must contain targets")
    prohibited = ["production ready", "validated sno", "proves arithmetic", "steering safe"]
    serialized = json.dumps(report, sort_keys=True).lower()
    leaked = [marker for marker in prohibited if marker in serialized]
    if leaked:
        raise ValueError(f"zoom-target report contains prohibited claim text: {leaked}")
    for target in targets:
        if target.get("recommended_next_resolution") != "Z2_REGIONAL_TOMOLOGY":
            raise ValueError(f"target {target.get('zoom_target_id')} has invalid next resolution")
        if not target.get("non_claims"):
            raise ValueError(f"target {target.get('zoom_target_id')} must declare non_claims")
    return {
        "schema_version": "sno.tomographic_zoom_targets_validation.v0",
        "valid": True,
        "source_scan_id": report.get("source_scan_id"),
        "target_count": len(targets),
        "observed_frame_count": report.get("observed_frame_count"),
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Build metadata-only zoom targets from a tomographic scan readout.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--readout", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    output = args.output.expanduser().resolve()
    assert_path_outside_repo(output, args.repo_root.resolve())
    report = build_zoom_targets(readout=json.loads(args.readout.read_text()))
    validation = validate_zoom_targets(report)
    write_json(output, report)
    print(json.dumps({"output": str(output), "validation": validation}, indent=2, sort_keys=True))


def validate_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate metadata-only tomographic zoom targets.")
    parser.add_argument("--targets", required=True, type=Path)
    args = parser.parse_args(argv)
    emit_validation_result(validate_zoom_targets(json.loads(args.targets.read_text())))
