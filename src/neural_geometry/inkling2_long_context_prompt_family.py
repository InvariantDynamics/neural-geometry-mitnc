"""Fail-closed validator for the Inkling-2-Mini long-context prompt-family contract.

The frozen contract
``protocols/measurement_contracts/neural_geometry_inkling2_long_context_prompt_family_v1.json``
binds two payload-free prompt sets (``long_context_compass_cycle_v0`` and
``long_context_compass_cycle_shuffled_labels_v0``) whose eight prompts each
exceed the 1024-token sliding window and mention their unit label near the
prompt start. It authorizes no model access, tokenization, or execution.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Mapping, Sequence

from neural_geometry import inkling2_observer as observer
from neural_geometry.artifact_io import canonical_json_sha256, load_json_object
from neural_geometry.cli_validation import emit_validation_result
from neural_geometry.prompt_sets import (
    PromptSet,
    load_prompt_set,
    prompt_set_path,
    sha256_file,
    validate_prompt_set,
)


CONTRACT_SCHEMA_VERSION = (
    "sno.neural_geometry_inkling2_long_context_prompt_family.v1"
)
CONTRACT_PATH = Path(
    "protocols/measurement_contracts/"
    "neural_geometry_inkling2_long_context_prompt_family_v1.json"
)
CONTRACT_CANONICAL_SHA256 = (
    "6de19c5f0e2674fc1226acd4dbb3434a9f6af28fbd7c951eecd8fec6e6938c2e"
)
CONTRACT_FILE_SHA256 = (
    "4e3724f9f07ce728dc951cc06a14ad2c98aae5cdd84aac0b1fe49a3550dabe47"
)
FAMILY_ID = "inkling2_long_context_compass_cycle_v1"
SLIDING_WINDOW_SIZE = 1024
TOKENIZER_SHA256 = (
    "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"
)
VALIDATION_SCHEMA_VERSION = (
    "sno.inkling2_long_context_prompt_family_validation.v1"
)

CONTRACT_STATUS = "PROMPT_FAMILY_FROZEN_NOT_EXECUTED"
CONTRACT_EVIDENCE_CLASS = (
    "PAYLOAD_FREE_LONG_CONTEXT_PROMPT_FAMILY_CONTRACT"
)
CONTRACT_CLAIM_CLASSIFICATION = (
    "prompt_family_contract_not_measurement_or_scientific_evidence"
)
TOKENIZER_FILE_NAME = "tokenizer.json"
TOKENIZER_READER = (
    "Inkling2Processor.from_pretrained; add_special_tokens=false"
)
EXPECTED_PROMPT_SET_ROLES = {
    "long_context_compass_cycle_v0": "long_context_positive",
    "long_context_compass_cycle_shuffled_labels_v0": (
        "long_context_shuffled_labels_control"
    ),
}
EXPECTED_PROMPT_SET_COUNT = 2
EXPECTED_PROMPT_COUNT_PER_SET = 8
EXPECTED_UNIT_COUNT_PER_SET = 8
EXPECTED_TOTAL_PROMPT_COUNT = 16
EXPECTED_MIN_INKLING_TOKEN_COUNT = 1381
EXPECTED_MAX_INKLING_TOKEN_COUNT = 1383
EXPECTED_TOTAL_ACTIVE_TOKEN_COUNT = 22112
EXPECTED_CYCLE_SIZE = 8
EXPECTED_AGGREGATION_METHOD = "mean_final_token_state"
EXPECTED_GROUP_FIELD = "label"
EXPECTED_UNIT_ORDER = "structure_index"
EXPECTED_CONCEPT_LABEL_POSITION = "near_prompt_start"
MIN_WORDS_PER_PROMPT = SLIDING_WINDOW_SIZE
LABEL_PREFIX_WORD_LIMIT = 20
LABEL_SUFFIX_WORD_LIMIT = 100
EXACT_TOKENIZER_VERIFIED = "verified"
EXACT_TOKENIZER_NOT_PERFORMED = "not_performed_without_tokenizer_path"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _validate_contract_header(contract: Mapping[str, Any]) -> None:
    _require(
        contract.get("schema_version") == CONTRACT_SCHEMA_VERSION,
        "contract schema_version mismatch",
    )
    _require(contract.get("family_id") == FAMILY_ID, "contract family_id mismatch")
    _require(contract.get("status") == CONTRACT_STATUS, "contract status mismatch")
    _require(
        contract.get("evidence_class") == CONTRACT_EVIDENCE_CLASS,
        "contract evidence_class mismatch",
    )
    _require(
        contract.get("claim_classification") == CONTRACT_CLAIM_CLASSIFICATION,
        "contract claim_classification mismatch",
    )
    _require(
        contract.get("scientific_claim_ready") is False,
        "contract scientific_claim_ready must be False",
    )
    _require(
        observer.SLIDING_WINDOW_SIZE == SLIDING_WINDOW_SIZE,
        "observer SLIDING_WINDOW_SIZE drifted",
    )
    _require(
        contract.get("sliding_window_size") == SLIDING_WINDOW_SIZE,
        "contract sliding_window_size mismatch",
    )
    tokenizer = contract.get("tokenizer")
    _require(
        isinstance(tokenizer, Mapping),
        "contract tokenizer binding must be an object",
    )
    _require(
        tokenizer.get("file_name") == TOKENIZER_FILE_NAME,
        "contract tokenizer file_name mismatch",
    )
    _require(
        tokenizer.get("sha256") == TOKENIZER_SHA256,
        "contract tokenizer sha256 drift from frozen contract value",
    )
    _require(
        observer.FROZEN_MODEL_FILES[TOKENIZER_FILE_NAME]["sha256"]
        == TOKENIZER_SHA256,
        "observer tokenizer sha256 drift from frozen TOKENIZER_SHA256",
    )
    _require(
        tokenizer.get("base_model_id") == observer.BASE_MODEL_ID
        == "thinkingmachines/Inkling-2-Mini",
        "contract tokenizer base_model_id mismatch",
    )
    _require(
        tokenizer.get("tokenizer_reader") == TOKENIZER_READER,
        "contract tokenizer_reader mismatch",
    )
    _require(
        contract.get("prompt_set_count") == EXPECTED_PROMPT_SET_COUNT,
        "contract prompt_set_count mismatch",
    )
    prompt_sets = contract.get("prompt_sets")
    _require(
        isinstance(prompt_sets, list)
        and len(prompt_sets) == EXPECTED_PROMPT_SET_COUNT,
        "contract prompt_sets must contain exactly "
        f"{EXPECTED_PROMPT_SET_COUNT} entries",
    )
    _require(
        contract.get("total_prompt_count") == EXPECTED_TOTAL_PROMPT_COUNT,
        "contract total_prompt_count mismatch",
    )
    _require(
        contract.get("min_inkling_token_count")
        == EXPECTED_MIN_INKLING_TOKEN_COUNT,
        "contract min_inkling_token_count mismatch",
    )
    _require(
        contract.get("max_inkling_token_count")
        == EXPECTED_MAX_INKLING_TOKEN_COUNT,
        "contract max_inkling_token_count mismatch",
    )
    _require(
        contract.get("total_active_token_count")
        == EXPECTED_TOTAL_ACTIVE_TOKEN_COUNT,
        "contract total_active_token_count mismatch",
    )
    _require(
        contract.get("all_prompts_exceed_sliding_window") is True,
        "contract all_prompts_exceed_sliding_window must be True",
    )
    limitations = contract.get("limitations")
    _require(
        isinstance(limitations, list)
        and bool(limitations)
        and all(isinstance(item, str) and item for item in limitations),
        "contract limitations must be a non-empty list of strings",
    )


def _load_tokenizer(tokenizer_path: Path) -> Any:
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:  # pragma: no cover - environment guard
        raise ValueError(
            "tokenizers is required when a tokenizer path is provided"
        ) from exc
    path = Path(tokenizer_path)
    _require(path.is_file(), f"tokenizer file not found: {path}")
    try:
        return Tokenizer.from_file(str(path))
    except Exception as exc:  # noqa: BLE001 - fail closed on any loader error
        raise ValueError(f"failed to load tokenizer from {path}: {exc}") from exc


def _validate_prompt_set_entry(
    entry: Mapping[str, Any],
    *,
    repo_root: Path,
    tokenizer: Any | None = None,
) -> list[int]:
    _require(isinstance(entry, Mapping), "prompt set entry must be an object")
    prompt_set_id = entry.get("prompt_set_id")
    _require(
        isinstance(prompt_set_id, str)
        and prompt_set_id in EXPECTED_PROMPT_SET_ROLES,
        f"unexpected prompt_set_id: {prompt_set_id!r}",
    )
    assert isinstance(prompt_set_id, str)
    expected_role = EXPECTED_PROMPT_SET_ROLES[prompt_set_id]
    _require(
        entry.get("role") == expected_role,
        f"prompt set {prompt_set_id} role mismatch: expected {expected_role!r}, "
        f"got {entry.get('role')!r}",
    )
    _require(
        entry.get("prompt_count") == EXPECTED_PROMPT_COUNT_PER_SET,
        f"prompt set {prompt_set_id} prompt_count must be "
        f"{EXPECTED_PROMPT_COUNT_PER_SET}",
    )
    _require(
        entry.get("unit_count") == EXPECTED_UNIT_COUNT_PER_SET,
        f"prompt set {prompt_set_id} unit_count must be "
        f"{EXPECTED_UNIT_COUNT_PER_SET}",
    )
    _require(
        entry.get("all_prompts_exceed_sliding_window") is True,
        f"prompt set {prompt_set_id} all_prompts_exceed_sliding_window "
        "must be True",
    )
    _require(
        entry.get("concept_label_position") == EXPECTED_CONCEPT_LABEL_POSITION,
        f"prompt set {prompt_set_id} concept_label_position must be "
        f"{EXPECTED_CONCEPT_LABEL_POSITION!r}",
    )

    file_path = prompt_set_path(repo_root, prompt_set_id)
    _require(
        file_path.is_file(),
        f"prompt set file not found: {file_path}",
    )
    recorded_file_sha256 = entry.get("file_sha256")
    actual_file_sha256 = sha256_file(file_path)
    _require(
        isinstance(recorded_file_sha256, str)
        and recorded_file_sha256 == actual_file_sha256,
        f"prompt set {prompt_set_id} file sha256 mismatch: expected "
        f"{recorded_file_sha256!r}, got {actual_file_sha256!r}",
    )

    prompt_set: PromptSet = load_prompt_set(repo_root, prompt_set_id)
    validation = validate_prompt_set(repo_root, prompt_set_id)
    _require(
        validation.get("valid") is True
        and validation.get("prompt_set_id") == prompt_set_id,
        f"prompt set {prompt_set_id} failed prompt-set validation",
    )
    _require(
        len(prompt_set.prompt_ids) == EXPECTED_PROMPT_COUNT_PER_SET,
        f"prompt set {prompt_set_id} must contain "
        f"{EXPECTED_PROMPT_COUNT_PER_SET} prompts",
    )
    _require(
        len(prompt_set.prompt_texts) == EXPECTED_PROMPT_COUNT_PER_SET,
        f"prompt set {prompt_set_id} prompt text count mismatch",
    )

    structure = prompt_set.structure
    _require(
        isinstance(structure, Mapping),
        f"prompt set {prompt_set_id} structure must be an object",
    )
    assert isinstance(structure, Mapping)
    _require(
        structure.get("type") == "cycle",
        f"prompt set {prompt_set_id} structure type must be 'cycle'",
    )
    _require(
        structure.get("cycle_size") == EXPECTED_CYCLE_SIZE,
        f"prompt set {prompt_set_id} cycle_size must be {EXPECTED_CYCLE_SIZE}",
    )
    _require(
        structure.get("label_field", EXPECTED_GROUP_FIELD) == EXPECTED_GROUP_FIELD,
        f"prompt set {prompt_set_id} structure label_field must be "
        f"{EXPECTED_GROUP_FIELD!r}",
    )
    _require(
        prompt_set.structure_indices is not None
        and sorted(prompt_set.structure_indices)
        == list(range(EXPECTED_CYCLE_SIZE)),
        f"prompt set {prompt_set_id} structure_indices must cover "
        f"0..{EXPECTED_CYCLE_SIZE - 1}",
    )

    aggregation = prompt_set.aggregation
    _require(
        isinstance(aggregation, Mapping),
        f"prompt set {prompt_set_id} aggregation must be an object",
    )
    assert isinstance(aggregation, Mapping)
    _require(
        aggregation.get("method") == EXPECTED_AGGREGATION_METHOD,
        f"prompt set {prompt_set_id} aggregation method must be "
        f"{EXPECTED_AGGREGATION_METHOD!r}",
    )
    _require(
        aggregation.get("group_field") == EXPECTED_GROUP_FIELD,
        f"prompt set {prompt_set_id} aggregation group_field must be "
        f"{EXPECTED_GROUP_FIELD!r}",
    )
    _require(
        aggregation.get("unit_order") == EXPECTED_UNIT_ORDER,
        f"prompt set {prompt_set_id} aggregation unit_order must be "
        f"{EXPECTED_UNIT_ORDER!r}",
    )

    counts = entry.get("inkling_token_counts")
    _require(
        isinstance(counts, list)
        and len(counts) == EXPECTED_PROMPT_COUNT_PER_SET
        and all(_is_int(count) for count in counts),
        f"prompt set {prompt_set_id} inkling_token_counts must be a list of "
        f"{EXPECTED_PROMPT_COUNT_PER_SET} integers",
    )
    assert isinstance(counts, list)
    int_counts = [int(count) for count in counts]
    _require(
        all(count > SLIDING_WINDOW_SIZE for count in int_counts),
        f"prompt set {prompt_set_id} has a recorded token count that does "
        f"not exceed sliding_window_size={SLIDING_WINDOW_SIZE}",
    )
    _require(
        entry.get("min_inkling_token_count") == min(int_counts),
        f"prompt set {prompt_set_id} min_inkling_token_count mismatch",
    )
    _require(
        entry.get("max_inkling_token_count") == max(int_counts),
        f"prompt set {prompt_set_id} max_inkling_token_count mismatch",
    )
    _require(
        entry.get("total_inkling_token_count") == sum(int_counts),
        f"prompt set {prompt_set_id} total_inkling_token_count mismatch",
    )

    for record, text in zip(prompt_set.prompt_records, prompt_set.prompt_texts):
        prompt_id = record.get("prompt_id")
        label = record.get(EXPECTED_GROUP_FIELD)
        _require(
            isinstance(label, str) and bool(label),
            f"prompt {prompt_id!r} in {prompt_set_id} has no unit label",
        )
        assert isinstance(label, str)
        words = text.split()
        _require(
            len(words) >= MIN_WORDS_PER_PROMPT,
            f"prompt {prompt_id!r} in {prompt_set_id} has {len(words)} words; "
            f"at least {MIN_WORDS_PER_PROMPT} are required",
        )
        _require(
            label in words[:LABEL_PREFIX_WORD_LIMIT],
            f"prompt {prompt_id!r} in {prompt_set_id} must mention unit label "
            f"{label!r} in its first {LABEL_PREFIX_WORD_LIMIT} words",
        )
        _require(
            label not in words[-LABEL_SUFFIX_WORD_LIMIT:],
            f"prompt {prompt_id!r} in {prompt_set_id} must not mention unit "
            f"label {label!r} in its final {LABEL_SUFFIX_WORD_LIMIT} words",
        )

    if tokenizer is not None:
        observed_counts: list[int] = []
        for text in prompt_set.prompt_texts:
            encoding = tokenizer.encode(text, add_special_tokens=False)
            observed_counts.append(len(encoding.ids))
        _require(
            observed_counts == int_counts,
            f"prompt set {prompt_set_id} tokenizer token counts "
            f"{observed_counts} do not match recorded inkling_token_counts "
            f"{int_counts}",
        )
        _require(
            all(count > SLIDING_WINDOW_SIZE for count in observed_counts),
            f"prompt set {prompt_set_id} has a tokenizer token count that "
            f"does not exceed sliding_window_size={SLIDING_WINDOW_SIZE}",
        )
    return int_counts


def validate_long_context_prompt_family(
    *,
    repo_root: Path,
    tokenizer_path: Path | None = None,
) -> dict[str, Any]:
    """Validate the frozen Inkling-2-Mini long-context prompt family contract.

    When ``tokenizer_path`` is omitted, the ``tokenizers`` package is never
    imported; recorded token counts and deterministic word-count lower bounds
    are validated instead.
    """

    root = Path(repo_root)
    contract_file = root / CONTRACT_PATH
    _require(
        contract_file.is_file(),
        f"contract file not found: {contract_file}",
    )
    try:
        contract = load_json_object(contract_file)
    except (OSError, ValueError) as exc:
        raise ValueError(
            f"failed to load contract {contract_file}: {exc}"
        ) from exc

    actual_file_sha256 = sha256_file(contract_file)
    _require(
        actual_file_sha256 == CONTRACT_FILE_SHA256,
        f"contract file sha256 mismatch: expected {CONTRACT_FILE_SHA256}, "
        f"got {actual_file_sha256}",
    )
    actual_canonical_sha256 = canonical_json_sha256(contract)
    _require(
        actual_canonical_sha256 == CONTRACT_CANONICAL_SHA256,
        f"contract canonical sha256 mismatch: expected "
        f"{CONTRACT_CANONICAL_SHA256}, got {actual_canonical_sha256}",
    )
    _validate_contract_header(contract)

    tokenizer = (
        _load_tokenizer(tokenizer_path) if tokenizer_path is not None else None
    )
    prompt_sets = contract["prompt_sets"]
    assert isinstance(prompt_sets, Sequence)
    seen_ids: set[str] = set()
    all_counts: list[int] = []
    for entry in prompt_sets:
        counts = _validate_prompt_set_entry(
            entry,
            repo_root=root,
            tokenizer=tokenizer,
        )
        prompt_set_id = entry["prompt_set_id"]
        _require(
            prompt_set_id not in seen_ids,
            f"duplicate prompt_set_id in contract: {prompt_set_id!r}",
        )
        seen_ids.add(prompt_set_id)
        all_counts.extend(counts)

    _require(
        seen_ids == set(EXPECTED_PROMPT_SET_ROLES),
        "contract prompt_sets must contain exactly "
        f"{sorted(EXPECTED_PROMPT_SET_ROLES)}",
    )
    _require(
        len(all_counts) == EXPECTED_TOTAL_PROMPT_COUNT,
        f"contract must cover {EXPECTED_TOTAL_PROMPT_COUNT} prompts",
    )
    _require(
        min(all_counts) == EXPECTED_MIN_INKLING_TOKEN_COUNT,
        "observed min_inkling_token_count mismatch",
    )
    _require(
        max(all_counts) == EXPECTED_MAX_INKLING_TOKEN_COUNT,
        "observed max_inkling_token_count mismatch",
    )
    _require(
        sum(all_counts) == EXPECTED_TOTAL_ACTIVE_TOKEN_COUNT,
        "observed total_active_token_count mismatch",
    )

    exact_verification = (
        EXACT_TOKENIZER_VERIFIED
        if tokenizer_path is not None
        else EXACT_TOKENIZER_NOT_PERFORMED
    )
    return {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": True,
        "errors": [],
        "family_id": FAMILY_ID,
        "prompt_set_count": len(prompt_sets),
        "prompt_count": len(all_counts),
        "min_inkling_token_count": min(all_counts),
        "max_inkling_token_count": max(all_counts),
        "total_active_token_count": sum(all_counts),
        "sliding_window_size": SLIDING_WINDOW_SIZE,
        "all_prompts_exceed_sliding_window": True,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "exact_tokenizer_verification": exact_verification,
        "scientific_claim_ready": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Validate the frozen Inkling-2-Mini long-context prompt-family "
            "contract without model access."
        )
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=Path.cwd(),
        help="Repository root containing protocols/.",
    )
    parser.add_argument(
        "--tokenizer",
        type=Path,
        default=None,
        help=(
            "Optional path to a tokenizers Tokenizer JSON file for exact "
            "token-count verification."
        ),
    )
    args = parser.parse_args(argv)
    report = validate_long_context_prompt_family(
        repo_root=args.repo_root,
        tokenizer_path=args.tokenizer,
    )
    emit_validation_result(report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
