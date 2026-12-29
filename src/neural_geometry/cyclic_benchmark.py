from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from neural_geometry.benchmark_contracts import (
    load_json,
    validate_gate_report,
    validate_benchmark_report_package,
    validate_benchmark_run_manifest,
    validate_split_assignment_manifest,
)
from neural_geometry.prompt_sets import PromptSet, load_prompt_set
from neural_geometry.smoke_gpt2 import assert_path_outside_repo


EXECUTION_PLAN_SCHEMA_VERSION = "sno.cyclic_benchmark_execution_plan.v0"
EXECUTION_PLAN_EVIDENCE_CLASS = "BENCHMARK_EXECUTION_PLAN_CONTRACT"
EXECUTION_PLAN_CLAIM_CLASSIFICATION = "execution_plan_not_benchmark_evidence"

DEFAULT_PROMPT_SET_IDS = [
    "weekdays_v0",
    "months_v0",
    "clock_hours_v0",
    "compass_octants_v0",
    "chromatic_notes_v0",
    "mod10_residues_v0",
    "letters_multitemplate_v0",
    "weekdays_shuffled_labels_v0",
    "weekdays_identity_control_v0",
    "weekdays_line_order_control_v0",
    "months_shuffled_labels_v0",
    "months_identity_control_v0",
    "months_line_order_control_v0",
    "clock_hours_shuffled_labels_v0",
    "compass_octants_shuffled_labels_v0",
    "chromatic_notes_shuffled_labels_v0",
    "mod10_residues_shuffled_labels_v0",
    "letters_multitemplate_shuffled_labels_v0",
]
POSITIVE_PROMPT_SET_IDS = {
    "weekdays_v0",
    "months_v0",
    "clock_hours_v0",
    "compass_octants_v0",
    "compass_octants_fullword_v0",
    "chromatic_notes_v0",
    "chromatic_notes_symbolic_v0",
    "diatonic_notes_v0",
    "mod10_addition_v0",
    "mod10_residues_v0",
    "months_offset_addition_v0",
}
NEGATIVE_CONTROL_PROMPT_SET_IDS = {
    "letters_multitemplate_v0",
    "weekdays_shuffled_labels_v0",
    "weekdays_identity_control_v0",
    "weekdays_line_order_control_v0",
    "months_shuffled_labels_v0",
    "months_identity_control_v0",
    "months_line_order_control_v0",
    "clock_hours_shuffled_labels_v0",
    "compass_octants_shuffled_labels_v0",
    "compass_octants_fullword_shuffled_labels_v0",
    "chromatic_notes_shuffled_labels_v0",
    "chromatic_notes_symbolic_shuffled_labels_v0",
    "diatonic_notes_shuffled_labels_v0",
    "mod10_addition_shuffled_labels_v0",
    "mod10_residues_shuffled_labels_v0",
    "months_offset_addition_shuffled_labels_v0",
    "letters_multitemplate_shuffled_labels_v0",
}


def safe_file_part(text: str) -> str:
    return "".join(character if character.isalnum() else "_" for character in text)


def payload_file_stem(frame_policy: dict[str, Any]) -> str:
    token_position = safe_file_part(str(frame_policy.get("token_position", "final_token")))
    layer_indices = frame_policy.get("layer_indices")
    if not isinstance(layer_indices, list) or not layer_indices:
        raise ValueError("frame_policy must contain non-empty layer_indices for payload file naming")
    layers = "_".join(str(int(layer_index)) for layer_index in layer_indices)
    return f"{token_position}_layers_{layers}"


def prompt_set_role(prompt_set_id: str) -> str:
    if prompt_set_id in POSITIVE_PROMPT_SET_IDS:
        return "positive_control"
    if prompt_set_id in NEGATIVE_CONTROL_PROMPT_SET_IDS:
        return "negative_control"
    return "candidate"


def prompt_set_contract(prompt_set: PromptSet) -> dict[str, Any]:
    return {
        "prompt_set_id": prompt_set.prompt_set_id,
        "sha256": prompt_set.checksum,
        "role": prompt_set_role(prompt_set.prompt_set_id),
        "evidence_class": prompt_set.evidence_class,
        "concept_family": prompt_set.concept_family,
        "ground_truth_topology": prompt_set.ground_truth_topology,
        "input_distribution": prompt_set.input_distribution,
        "default_token_position": prompt_set.default_token_position,
        "prompt_count": len(prompt_set.prompt_ids),
        "structure_type": prompt_set.structure.get("type") if prompt_set.structure else None,
        "structure_unit_count": len(prompt_set.structure_unit_ids or prompt_set.prompt_ids),
        "aggregation": prompt_set.aggregation,
        "prompt_text_persisted": False,
    }


def validate_contract_alignment(
    *,
    run_manifest: dict[str, Any],
    split_manifest: dict[str, Any],
    gate_report: dict[str, Any],
    report_package: dict[str, Any],
) -> None:
    benchmark_id = run_manifest["benchmark_id"]
    if split_manifest["benchmark_id"] != benchmark_id:
        raise ValueError("split manifest benchmark_id does not match run manifest")
    if report_package["benchmark_id"] != benchmark_id:
        raise ValueError("report package benchmark_id does not match run manifest")
    if split_manifest["split_manifest_id"] != run_manifest["split_manifest_id"]:
        raise ValueError("split_manifest_id does not match run manifest")
    if gate_report["benchmark_id"] != benchmark_id:
        raise ValueError("gate report benchmark_id does not match run manifest")
    if gate_report["gate_report_id"] != run_manifest["gate_report_id"]:
        raise ValueError("gate_report_id does not match run manifest")
    if report_package["run_manifest_id"] != run_manifest["run_manifest_id"]:
        raise ValueError("report package run_manifest_id does not match run manifest")
    if report_package["gate_report_id"] != run_manifest["gate_report_id"]:
        raise ValueError("report package gate_report_id does not match run manifest")


def build_cyclic_benchmark_execution_plan(
    *,
    repo_root: Path,
    run_manifest_path: Path,
    split_manifest_path: Path,
    gate_report_path: Path,
    report_package_path: Path,
    output_dir: Path,
    prompt_set_ids: list[str] | None = None,
) -> dict[str, Any]:
    repo_root = repo_root.resolve()
    output_dir = output_dir.resolve()
    assert_path_outside_repo(output_dir, repo_root)

    run_manifest = load_json(run_manifest_path)
    split_manifest = load_json(split_manifest_path)
    gate_report = load_json(gate_report_path)
    report_package = load_json(report_package_path)
    run_validation = validate_benchmark_run_manifest(run_manifest, base_dir=run_manifest_path.parent)
    split_validation = validate_split_assignment_manifest(split_manifest)
    gate_validation = validate_gate_report(gate_report)
    report_validation = validate_benchmark_report_package(report_package)
    validate_contract_alignment(
        run_manifest=run_manifest,
        split_manifest=split_manifest,
        gate_report=gate_report,
        report_package=report_package,
    )

    requested_prompt_set_ids = prompt_set_ids or DEFAULT_PROMPT_SET_IDS
    prompt_sets = [load_prompt_set(repo_root, prompt_set_id) for prompt_set_id in requested_prompt_set_ids]
    prompt_contracts = [prompt_set_contract(prompt_set) for prompt_set in prompt_sets]
    positive_count = sum(1 for item in prompt_contracts if item["role"] == "positive_control")
    negative_count = sum(1 for item in prompt_contracts if item["role"] == "negative_control")
    if positive_count < 2:
        raise ValueError("cyclic benchmark plan requires weekday and month positive prompt sets")
    if negative_count < 2:
        raise ValueError("cyclic benchmark plan requires at least two negative-control prompt sets")
    payload_stem = payload_file_stem(run_manifest["frame_policy"])

    return {
        "schema_version": EXECUTION_PLAN_SCHEMA_VERSION,
        "benchmark_id": run_manifest["benchmark_id"],
        "run_manifest_id": run_manifest["run_manifest_id"],
        "split_manifest_id": run_manifest["split_manifest_id"],
        "gate_report_id": run_manifest["gate_report_id"],
        "report_package_id": report_package["report_package_id"],
        "evidence_class": EXECUTION_PLAN_EVIDENCE_CLASS,
        "claim_classification": EXECUTION_PLAN_CLAIM_CLASSIFICATION,
        "model_ref": run_manifest["model_ref"],
        "frame_policy": run_manifest["frame_policy"],
        "split_roles": split_validation["split_roles"],
        "gate_ids": gate_validation["gate_ids"],
        "prompt_sets": prompt_contracts,
        "contract_validations": {
            "run_manifest": run_validation,
            "split_manifest": split_validation,
            "gate_report": gate_validation,
            "report_package": report_validation,
        },
        "artifact_policy": {
            "output_dir": str(output_dir),
            "raw_payloads_in_git": False,
            "prompt_text_persisted": False,
            "expected_payload_files": [
                f"activations/{payload_stem}.safetensors",
                f"behavior/{payload_stem}.jsonl",
                "metrics/metric_bundle.json",
            ],
            "expected_manifest_files": [
                "activation_manifest.json",
                "behavior_manifest.json",
                "metric_bundle_manifest.json",
                "benchmark_report_package.json",
            ],
        },
        "execution_steps": [
            "validate contract alignment before model execution",
            "load pinned model revision from local Hugging Face cache",
            "extract final-token hidden states for declared layers and prompt sets",
            "write activation and behavior payloads outside Git",
            "compute metric bundle and baseline/control outcomes outside Git",
            "emit metadata-only manifests and claim-blocking report package",
            "validate emitted manifests with ng-validate-benchmark-contract",
        ],
        "limitations": [
            "execution plan only; not benchmark evidence",
            "does not run model inference or compute activation, behavior, or metric payloads",
            "does not validate Projection Shadow, topology recovery, H1, H2, behavior alignment, or steering claims",
            "requires failed gates and controls to be preserved as claim-blocking report outputs",
        ],
        "valid": True,
    }


def write_execution_plan(plan: dict[str, Any], output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    path = output_dir / "cyclic_benchmark_execution_plan.json"
    path.write_text(json.dumps(plan, indent=2, sort_keys=True) + "\n")
    return path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare a contract-aligned cyclic benchmark execution plan.")
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument("--run-manifest", required=True, type=Path)
    parser.add_argument("--split-manifest", required=True, type=Path)
    parser.add_argument("--gate-report", required=True, type=Path)
    parser.add_argument("--report-package", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--prompt-set", action="append", dest="prompt_sets")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    plan = build_cyclic_benchmark_execution_plan(
        repo_root=args.repo_root,
        run_manifest_path=args.run_manifest,
        split_manifest_path=args.split_manifest,
        gate_report_path=args.gate_report,
        report_package_path=args.report_package,
        output_dir=args.output_dir,
        prompt_set_ids=args.prompt_sets,
    )
    path = write_execution_plan(plan, args.output_dir.resolve())
    print(json.dumps({"plan": str(path), "valid": True}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
