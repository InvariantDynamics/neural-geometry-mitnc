from __future__ import annotations

import json
import hashlib
import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Any


ALLOWED_EVIDENCE_CLASSES = {"EXPLORATORY_FIXTURE", "EXPLORATORY_CONTROL_FIXTURE"}
PROHIBITED_PROMPT_SET_FIELDS = {"activation", "activations", "hidden_state", "hidden_states", "model_output", "model_outputs"}


@dataclass(frozen=True)
class PromptSet:
    prompt_set_id: str
    path: Path
    checksum: str
    evidence_class: str
    concept_family: str
    ground_truth_topology: str
    input_distribution: str
    default_token_position: str
    operation: dict[str, Any] | None
    structure: dict[str, Any] | None
    aggregation: dict[str, Any] | None
    prompt_records: list[dict[str, Any]]
    labels: list[str]
    structure_indices: list[int] | None
    structure_unit_ids: list[str] | None
    structure_unit_labels: list[str] | None
    structure_unit_indices: list[int] | None
    cycle_indices: list[int] | None
    prompt_ids: list[str]
    prompt_texts: list[str]
    limitations: list[str]


def prompt_set_path(repo_root: Path, prompt_set_id: str) -> Path:
    if "/" in prompt_set_id or ".." in prompt_set_id:
        raise ValueError(f"invalid prompt_set_id: {prompt_set_id!r}")
    return repo_root / "protocols" / "prompt_sets" / f"{prompt_set_id}.json"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_prompt_set(repo_root: Path, prompt_set_id: str) -> PromptSet:
    path = prompt_set_path(repo_root, prompt_set_id)
    payload = json.loads(path.read_text())
    _validate_prompt_set_payload(payload, prompt_set_id, path)
    prompts = payload["prompts"]
    structure = payload.get("structure")
    structure_units = _structure_units(prompts, structure)
    structure_indices = _structure_indices(prompts, structure)
    return PromptSet(
        prompt_set_id=payload["prompt_set_id"],
        path=path,
        checksum=sha256_file(path),
        evidence_class=payload["evidence_class"],
        concept_family=payload["concept_family"],
        ground_truth_topology=payload["ground_truth_topology"],
        input_distribution=payload["input_distribution"],
        default_token_position=payload["default_token_position"],
        operation=payload.get("operation"),
        structure=structure,
        aggregation=structure.get("aggregation") if structure else None,
        prompt_records=prompts,
        labels=[item.get("label", item["prompt_id"]) for item in prompts],
        structure_indices=structure_indices,
        structure_unit_ids=[item["unit_id"] for item in structure_units] if structure_units else None,
        structure_unit_labels=[item["label"] for item in structure_units] if structure_units else None,
        structure_unit_indices=[item["index"] for item in structure_units] if structure_units else None,
        cycle_indices=structure_indices if structure and structure.get("type") == "cycle" else None,
        prompt_ids=[item["prompt_id"] for item in prompts],
        prompt_texts=[item["text"] for item in prompts],
        limitations=list(payload.get("limitations", [])),
    )


def _validate_prompt_set_payload(payload: dict[str, Any], prompt_set_id: str, path: Path) -> None:
    prohibited_top_level = sorted(PROHIBITED_PROMPT_SET_FIELDS & set(payload))
    if prohibited_top_level:
        raise ValueError(f"prompt set {path} must not embed activation or model-output payload fields: {prohibited_top_level}")
    required = [
        "schema_version",
        "prompt_set_id",
        "evidence_class",
        "concept_family",
        "ground_truth_topology",
        "input_distribution",
        "default_token_position",
        "prompts",
    ]
    missing = [key for key in required if key not in payload]
    if missing:
        raise ValueError(f"prompt set {path} is missing required fields: {missing}")
    if payload["schema_version"] != "sno.prompt_set.v0":
        raise ValueError(f"unsupported prompt set schema: {payload['schema_version']!r}")
    if payload["prompt_set_id"] != prompt_set_id:
        raise ValueError(f"prompt set ID mismatch: expected {prompt_set_id!r}, got {payload['prompt_set_id']!r}")
    for field in ("evidence_class", "concept_family", "ground_truth_topology", "input_distribution", "default_token_position"):
        if not isinstance(payload[field], str) or not payload[field]:
            raise ValueError(f"prompt set {path} has invalid {field}: {payload[field]!r}")
    if payload["evidence_class"] not in ALLOWED_EVIDENCE_CLASSES:
        raise ValueError(f"unsupported prompt set evidence_class: {payload['evidence_class']!r}")
    if payload["default_token_position"] != "final_token":
        raise ValueError(f"unsupported prompt set default_token_position: {payload['default_token_position']!r}")
    limitations = payload.get("limitations", [])
    if limitations is not None and (not isinstance(limitations, list) or any(not isinstance(item, str) or not item for item in limitations)):
        raise ValueError(f"prompt set {path} limitations must be non-empty strings")
    prompts = payload["prompts"]
    if not isinstance(prompts, list) or not prompts:
        raise ValueError(f"prompt set {path} must contain at least one prompt")
    seen: set[str] = set()
    for item in prompts:
        if not isinstance(item, dict) or not item.get("prompt_id") or not item.get("text"):
            raise ValueError(f"prompt set {path} has invalid prompt entry: {item!r}")
        prohibited_prompt_fields = sorted(PROHIBITED_PROMPT_SET_FIELDS & set(item))
        if prohibited_prompt_fields:
            raise ValueError(f"prompt set {path} prompt must not embed activation or model-output payload fields: {prohibited_prompt_fields}")
        prompt_id = item["prompt_id"]
        if prompt_id in seen:
            raise ValueError(f"prompt set {path} has duplicate prompt_id: {prompt_id}")
        seen.add(prompt_id)
    operation = payload.get("operation")
    if operation is not None:
        _validate_operation_contract(operation, prompts, path)
    structure = payload.get("structure")
    if structure is None:
        return
    structure_type = structure.get("type")
    if structure_type not in {"cycle", "line"}:
        raise ValueError(f"unsupported prompt set structure type: {structure_type!r}")
    size_key = "cycle_size" if structure_type == "cycle" else "line_size"
    expected_distance = "cyclic_shortest_path" if structure_type == "cycle" else "line_shortest_path"
    structure_size = structure.get(size_key)
    minimum_size = 3 if structure_type == "cycle" else 2
    if not isinstance(structure_size, int) or structure_size < minimum_size:
        raise ValueError(f"prompt set {path} has invalid {size_key}: {structure_size!r}")
    index_field = structure.get("index_field")
    label_field = structure.get("label_field", "label")
    if not isinstance(index_field, str) or not index_field:
        raise ValueError(f"prompt set {path} has invalid index_field")
    if not isinstance(label_field, str) or not label_field:
        raise ValueError(f"prompt set {path} has invalid label_field")
    aggregation = structure.get("aggregation")
    if aggregation is not None:
        if not isinstance(aggregation, dict):
            raise ValueError(f"prompt set {path} has invalid aggregation contract")
        if aggregation.get("method") != "mean_final_token_state":
            raise ValueError(f"prompt set {path} has unsupported aggregation method: {aggregation.get('method')!r}")
        if aggregation.get("group_field", label_field) != label_field:
            raise ValueError(f"prompt set {path} aggregation group_field must match label_field")
        if aggregation.get("unit_order") != "structure_index":
            raise ValueError(f"prompt set {path} aggregation unit_order must be structure_index")
    if structure.get("distance") != expected_distance:
        raise ValueError(f"prompt set {path} has invalid distance for {structure_type}: {structure.get('distance')!r}")
    indices: list[int] = []
    index_to_label: dict[int, str] = {}
    label_to_index: dict[str, int] = {}
    for item in prompts:
        if label_field not in item or index_field not in item:
            raise ValueError(f"structured prompt set {path} requires label and {index_field} for every prompt")
        structure_index = item[index_field]
        if not isinstance(structure_index, int) or not 0 <= structure_index < structure_size:
            raise ValueError(f"structured prompt set {path} has invalid {index_field}: {structure_index!r}")
        label = item[label_field]
        if not isinstance(label, str) or not label:
            raise ValueError(f"structured prompt set {path} has invalid {label_field}: {label!r}")
        if structure_index in index_to_label and index_to_label[structure_index] != label:
            raise ValueError(f"structured prompt set {path} maps {index_field}={structure_index} to multiple labels")
        if label in label_to_index and label_to_index[label] != structure_index:
            raise ValueError(f"structured prompt set {path} maps {label_field}={label!r} to multiple indices")
        index_to_label[structure_index] = label
        label_to_index[label] = structure_index
        indices.append(structure_index)
    if aggregation is None and len(set(indices)) != len(indices):
        raise ValueError(f"structured prompt set {path} has duplicate {index_field} values")
    if sorted(index_to_label) != list(range(structure_size)):
        raise ValueError(f"structured prompt set {path} must cover every {index_field} from 0 to {structure_size - 1}")


def validate_prompt_set(repo_root: Path, prompt_set_id: str) -> dict[str, Any]:
    prompt_set = load_prompt_set(repo_root, prompt_set_id)
    return {
        "schema_version": "sno.prompt_set_validation.v0",
        "prompt_set_id": prompt_set.prompt_set_id,
        "path": str(prompt_set.path),
        "sha256": prompt_set.checksum,
        "evidence_class": prompt_set.evidence_class,
        "concept_family": prompt_set.concept_family,
        "ground_truth_topology": prompt_set.ground_truth_topology,
        "input_distribution": prompt_set.input_distribution,
        "default_token_position": prompt_set.default_token_position,
        "operation_type": prompt_set.operation.get("type") if prompt_set.operation else None,
        "operation_modulus": prompt_set.operation.get("modulus") if prompt_set.operation else None,
        "candidate_fourier_periods": prompt_set.operation.get("candidate_fourier_periods") if prompt_set.operation else None,
        "prompt_count": len(prompt_set.prompt_ids),
        "structure_type": prompt_set.structure.get("type") if prompt_set.structure else None,
        "structure_unit_count": len(prompt_set.structure_unit_ids or []),
        "aggregation_method": prompt_set.aggregation.get("method") if prompt_set.aggregation else None,
        "limitations": [
            "prompt set validation only; not model evidence",
            "validates public fixture contract shape and structure metadata without running model inference",
            "does not validate Projection Shadow, topology recovery, steering, H1, or H2 claims",
        ],
        "valid": True,
    }


def _validate_operation_contract(operation: dict[str, Any], prompts: list[dict[str, Any]], path: Path) -> None:
    if not isinstance(operation, dict):
        raise ValueError(f"prompt set {path} has invalid operation contract")
    operation_type = operation.get("type")
    if operation_type not in {"modular_addition", "cyclic_offset_addition"}:
        raise ValueError(f"prompt set {path} has unsupported operation type: {operation_type!r}")
    modulus = operation.get("modulus")
    if not isinstance(modulus, int) or modulus < 2:
        raise ValueError(f"prompt set {path} has invalid operation modulus: {modulus!r}")
    operand_fields = operation.get("operand_fields")
    if (
        not isinstance(operand_fields, list)
        or len(operand_fields) != 2
        or any(not isinstance(field, str) or not field for field in operand_fields)
    ):
        raise ValueError(f"prompt set {path} operation operand_fields must contain two field names")
    expected_index_field = operation.get("expected_index_field", "expected_result_index")
    expected_label_field = operation.get("expected_label_field", "expected_label")
    if not isinstance(expected_index_field, str) or not expected_index_field:
        raise ValueError(f"prompt set {path} has invalid operation expected_index_field")
    if not isinstance(expected_label_field, str) or not expected_label_field:
        raise ValueError(f"prompt set {path} has invalid operation expected_label_field")
    candidate_periods = operation.get("candidate_fourier_periods", [])
    if not isinstance(candidate_periods, list) or any(
        not isinstance(period, int) or period < 2 for period in candidate_periods
    ):
        raise ValueError(f"prompt set {path} operation candidate_fourier_periods must be integers >= 2")
    for item in prompts:
        left = item.get(operand_fields[0])
        right = item.get(operand_fields[1])
        expected_index = item.get(expected_index_field)
        expected_label = item.get(expected_label_field)
        if not isinstance(left, int) or not isinstance(right, int):
            raise ValueError(f"prompt set {path} operation prompts require integer operands")
        if not isinstance(expected_index, int) or not 0 <= expected_index < modulus:
            raise ValueError(f"prompt set {path} has invalid {expected_index_field}: {expected_index!r}")
        if expected_index != (left + right) % modulus:
            raise ValueError(
                f"prompt set {path} expected result does not match operation contract for prompt {item.get('prompt_id')!r}"
            )
        if not isinstance(expected_label, str) or not expected_label:
            raise ValueError(f"prompt set {path} has invalid {expected_label_field}: {expected_label!r}")


def validate_prompt_sets(repo_root: Path, prompt_set_ids: list[str]) -> dict[str, Any]:
    reports = [validate_prompt_set(repo_root, prompt_set_id) for prompt_set_id in prompt_set_ids]
    return {
        "schema_version": "sno.prompt_set_collection_validation.v0",
        "repo_root": str(repo_root),
        "prompt_set_count": len(reports),
        "prompt_sets": reports,
        "valid": True,
    }


def _structure_indices(prompts: list[dict[str, Any]], structure: dict[str, Any] | None) -> list[int] | None:
    if not structure:
        return None
    index_field = structure["index_field"]
    return [int(item[index_field]) for item in prompts]


def _structure_units(prompts: list[dict[str, Any]], structure: dict[str, Any] | None) -> list[dict[str, Any]] | None:
    if not structure:
        return None
    index_field = structure["index_field"]
    label_field = structure.get("label_field", "label")
    units_by_index: dict[int, dict[str, Any]] = {}
    for item in prompts:
        structure_index = int(item[index_field])
        label = item[label_field]
        unit = units_by_index.setdefault(
            structure_index,
            {
                "unit_id": f"{label_field}_{label}",
                "label": label,
                "index": structure_index,
                "prompt_ids": [],
            },
        )
        unit["prompt_ids"].append(item["prompt_id"])
    return [units_by_index[index] for index in sorted(units_by_index)]


def list_prompt_set_ids(repo_root: Path) -> list[str]:
    prompt_set_dir = repo_root / "protocols" / "prompt_sets"
    return sorted(path.stem for path in prompt_set_dir.glob("*.json"))


def validate_prompt_set_main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Validate versioned exploratory prompt-set fixture JSON files.")
    parser.add_argument("--repo-root", default=".", help="Repository root containing protocols/prompt_sets.")
    parser.add_argument("--prompt-set", action="append", help="Prompt set ID to validate. Can be repeated.")
    parser.add_argument("--all", action="store_true", help="Validate all prompt-set JSON files under protocols/prompt_sets.")
    args = parser.parse_args(argv)
    repo_root = Path(args.repo_root).resolve()
    if args.all:
        prompt_set_ids = list_prompt_set_ids(repo_root)
    elif args.prompt_set:
        prompt_set_ids = args.prompt_set
    else:
        raise SystemExit("use --all or at least one --prompt-set")
    print(json.dumps(validate_prompt_sets(repo_root, prompt_set_ids), indent=2, sort_keys=True))
