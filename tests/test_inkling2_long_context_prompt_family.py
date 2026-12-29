from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable

import pytest

from neural_geometry import (
    inkling2_long_context_prompt_family as family_module,
)
from neural_geometry.artifact_io import canonical_json_sha256
from neural_geometry.inkling2_long_context_prompt_family import (
    CONTRACT_CANONICAL_SHA256,
    CONTRACT_FILE_SHA256,
    CONTRACT_PATH,
    FAMILY_ID,
    TOKENIZER_SHA256,
    VALIDATION_SCHEMA_VERSION,
    _validate_prompt_set_entry,
    main,
    validate_long_context_prompt_family,
)

ROOT = Path(__file__).resolve().parents[1]
PROMPT_SET_IDS = (
    "long_context_compass_cycle_v0",
    "long_context_compass_cycle_shuffled_labels_v0",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _build_temp_repo(
    tmp_path: Path,
    *,
    prompt_mutator: Callable[[str, dict[str, Any]], None] | None = None,
    contract_mutator: Callable[[dict[str, Any]], None] | None = None,
    refresh_prompt_file_sha: bool = False,
) -> tuple[Path, dict[str, str], dict[str, Any]]:
    repo = tmp_path / "repo"
    contract = _load_json(ROOT / CONTRACT_PATH)
    for entry in contract["prompt_sets"]:
        prompt_set_id = entry["prompt_set_id"]
        payload = _load_json(
            ROOT / "protocols" / "prompt_sets" / f"{prompt_set_id}.json"
        )
        if prompt_mutator is not None:
            prompt_mutator(prompt_set_id, payload)
        destination = (
            repo / "protocols" / "prompt_sets" / f"{prompt_set_id}.json"
        )
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        if refresh_prompt_file_sha:
            entry["file_sha256"] = _sha256_file(destination)
    if contract_mutator is not None:
        contract_mutator(contract)
    contract_destination = repo / CONTRACT_PATH
    contract_destination.parent.mkdir(parents=True, exist_ok=True)
    contract_destination.write_text(
        json.dumps(contract, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    hashes = {
        "file_sha256": _sha256_file(contract_destination),
        "canonical_sha256": canonical_json_sha256(contract),
    }
    return repo, hashes, contract


def _bind_temp_contract(
    monkeypatch: pytest.MonkeyPatch, hashes: dict[str, str]
) -> None:
    monkeypatch.setattr(
        family_module,
        "CONTRACT_CANONICAL_SHA256",
        hashes["canonical_sha256"],
    )
    monkeypatch.setattr(
        family_module,
        "CONTRACT_FILE_SHA256",
        hashes["file_sha256"],
    )


def test_long_context_prompt_family_validates_frozen_repo() -> None:
    report = validate_long_context_prompt_family(repo_root=ROOT)

    assert report == {
        "schema_version": VALIDATION_SCHEMA_VERSION,
        "valid": True,
        "errors": [],
        "family_id": FAMILY_ID,
        "prompt_set_count": 2,
        "prompt_count": 16,
        "min_inkling_token_count": 1381,
        "max_inkling_token_count": 1383,
        "total_active_token_count": 22112,
        "sliding_window_size": 1024,
        "all_prompts_exceed_sliding_window": True,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "exact_tokenizer_verification": "not_performed_without_tokenizer_path",
        "scientific_claim_ready": False,
    }
    assert report["tokenizer_sha256"] == TOKENIZER_SHA256
    assert report["scientific_claim_ready"] is False


def test_main_prints_validation_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--repo-root", str(ROOT)]) == 0
    output = capsys.readouterr().out
    report = json.loads(output)
    assert report["valid"] is True
    assert report["family_id"] == FAMILY_ID
    assert report["prompt_count"] == 16
    assert (
        report["exact_tokenizer_verification"]
        == "not_performed_without_tokenizer_path"
    )


def test_validator_does_not_import_tokenizers_without_tokenizer_path() -> None:
    script = (
        "import sys\n"
        "from pathlib import Path\n"
        f"sys.path.insert(0, {str(ROOT / 'src')!r})\n"
        "from neural_geometry.inkling2_long_context_prompt_family import "
        "validate_long_context_prompt_family\n"
        f"validate_long_context_prompt_family(repo_root=Path({str(ROOT)!r}))\n"
        "assert 'tokenizers' not in sys.modules, 'tokenizers was imported'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        cwd=ROOT,
        env=os.environ.copy(),
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_rejects_tampered_contract_content(tmp_path: Path) -> None:
    def mutate(contract: dict[str, Any]) -> None:
        contract["all_prompts_exceed_sliding_window"] = False

    repo, _, _ = _build_temp_repo(
        tmp_path, contract_mutator=mutate, refresh_prompt_file_sha=True
    )
    with pytest.raises(ValueError, match="contract file sha256 mismatch"):
        validate_long_context_prompt_family(repo_root=repo)


def test_rejects_tampered_contract_tokenizer_sha_with_matching_digests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def mutate(contract: dict[str, Any]) -> None:
        contract["tokenizer"]["sha256"] = "0" * 64

    repo, hashes, _ = _build_temp_repo(
        tmp_path, contract_mutator=mutate, refresh_prompt_file_sha=True
    )
    _bind_temp_contract(monkeypatch, hashes)
    with pytest.raises(ValueError, match="contract tokenizer sha256"):
        validate_long_context_prompt_family(repo_root=repo)


def test_rejects_all_prompts_exceed_sliding_window_tampering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def mutate(contract: dict[str, Any]) -> None:
        contract["all_prompts_exceed_sliding_window"] = False

    repo, hashes, _ = _build_temp_repo(
        tmp_path, contract_mutator=mutate, refresh_prompt_file_sha=True
    )
    _bind_temp_contract(monkeypatch, hashes)
    with pytest.raises(
        ValueError, match="all_prompts_exceed_sliding_window must be True"
    ):
        validate_long_context_prompt_family(repo_root=repo)


def test_rejects_prompt_set_file_sha_mismatch(tmp_path: Path) -> None:
    def shorten(prompt_set_id: str, payload: dict[str, Any]) -> None:
        if prompt_set_id != PROMPT_SET_IDS[0]:
            return
        payload["prompts"][0]["text"] = " ".join(
            payload["prompts"][0]["text"].split()[:10]
        )

    # Do not refresh the contract's file_sha256: the prompt-set file changed.
    repo, _, _ = _build_temp_repo(tmp_path, prompt_mutator=shorten)
    with pytest.raises(ValueError, match="file sha256 mismatch"):
        validate_long_context_prompt_family(repo_root=repo)


def test_rejects_swapped_prompt_set_file(tmp_path: Path) -> None:
    swapped = _load_json(
        ROOT / "protocols" / "prompt_sets" / f"{PROMPT_SET_IDS[1]}.json"
    )
    repo, _, _ = _build_temp_repo(tmp_path)
    # Overwrite the positive prompt-set file with the shuffled control file.
    destination = repo / "protocols" / "prompt_sets" / f"{PROMPT_SET_IDS[0]}.json"
    destination.write_text(
        json.dumps(swapped, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="file sha256 mismatch"):
        validate_long_context_prompt_family(repo_root=repo)


def test_rejects_swapped_prompt_set_content_with_matching_file_sha(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    source = _load_json(
        ROOT / "protocols" / "prompt_sets" / f"{PROMPT_SET_IDS[1]}.json"
    )

    def swap(prompt_set_id: str, payload: dict[str, Any]) -> None:
        if prompt_set_id == PROMPT_SET_IDS[0]:
            payload.clear()
            payload.update(source)

    repo, hashes, _ = _build_temp_repo(
        tmp_path, prompt_mutator=swap, refresh_prompt_file_sha=True
    )
    _bind_temp_contract(monkeypatch, hashes)
    with pytest.raises(ValueError, match="prompt set ID mismatch"):
        validate_long_context_prompt_family(repo_root=repo)


def test_rejects_prompt_text_shorter_than_sliding_window(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def shorten(prompt_set_id: str, payload: dict[str, Any]) -> None:
        if prompt_set_id != PROMPT_SET_IDS[0]:
            return
        words = payload["prompts"][0]["text"].split()
        payload["prompts"][0]["text"] = " ".join(words[:500])

    repo, hashes, _ = _build_temp_repo(
        tmp_path, prompt_mutator=shorten, refresh_prompt_file_sha=True
    )
    _bind_temp_contract(monkeypatch, hashes)
    with pytest.raises(ValueError, match="at least 1024 are required"):
        validate_long_context_prompt_family(repo_root=repo)


def test_rejects_unit_label_in_final_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def move_label_to_end(prompt_set_id: str, payload: dict[str, Any]) -> None:
        if prompt_set_id != PROMPT_SET_IDS[0]:
            return
        prompt = payload["prompts"][0]
        label = prompt["label"]
        words = prompt["text"].split()
        # Keep the label near the start and also append it to the end.
        words.append(label)
        prompt["text"] = " ".join(words)

    repo, hashes, contract = _build_temp_repo(
        tmp_path, prompt_mutator=move_label_to_end, refresh_prompt_file_sha=True
    )
    _bind_temp_contract(monkeypatch, hashes)
    with pytest.raises(ValueError, match="final 100 words"):
        validate_long_context_prompt_family(repo_root=repo)

    # Direct helper check against the same temp repo.
    entry = contract["prompt_sets"][0]
    with pytest.raises(ValueError, match="final 100 words"):
        _validate_prompt_set_entry(entry, repo_root=repo)


def test_rejects_unit_label_missing_from_first_twenty_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def remove_early_label(prompt_set_id: str, payload: dict[str, Any]) -> None:
        if prompt_set_id != PROMPT_SET_IDS[0]:
            return
        prompt = payload["prompts"][0]
        label = prompt["label"]
        words = [word for word in prompt["text"].split() if word != label]
        # Re-insert the label far from the start and far from the end.
        words.insert(500, label)
        prompt["text"] = " ".join(words)

    repo, hashes, _ = _build_temp_repo(
        tmp_path, prompt_mutator=remove_early_label, refresh_prompt_file_sha=True
    )
    _bind_temp_contract(monkeypatch, hashes)
    with pytest.raises(ValueError, match="first 20 words"):
        validate_long_context_prompt_family(repo_root=repo)


def test_rejects_recorded_token_counts_mismatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def mutate_counts(prompt_set_id: str, payload: dict[str, Any]) -> None:
        del prompt_set_id, payload

    def mutate_contract(contract: dict[str, Any]) -> None:
        entry = contract["prompt_sets"][0]
        entry["inkling_token_counts"][0] = 1024
        entry["min_inkling_token_count"] = min(entry["inkling_token_counts"])
        entry["total_inkling_token_count"] = sum(
            entry["inkling_token_counts"]
        )

    repo, hashes, _ = _build_temp_repo(
        tmp_path,
        prompt_mutator=mutate_counts,
        contract_mutator=mutate_contract,
        refresh_prompt_file_sha=True,
    )
    _bind_temp_contract(monkeypatch, hashes)
    with pytest.raises(ValueError, match="does not exceed sliding_window_size"):
        validate_long_context_prompt_family(repo_root=repo)


def test_rejects_fake_tokenizer_with_mismatched_token_counts(
    tmp_path: Path,
) -> None:
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    tokenizer = Tokenizer(WordLevel({"hello": 0}, unk_token="hello"))
    tokenizer_path = tmp_path / "tokenizer.json"
    tokenizer.save(str(tokenizer_path))

    with pytest.raises(ValueError, match="tokenizer token counts"):
        validate_long_context_prompt_family(
            repo_root=ROOT,
            tokenizer_path=tokenizer_path,
        )


def test_rejects_missing_tokenizer_file(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="tokenizer file not found"):
        validate_long_context_prompt_family(
            repo_root=ROOT,
            tokenizer_path=tmp_path / "missing-tokenizer.json",
        )


def test_module_constants_match_frozen_inputs() -> None:
    from neural_geometry import inkling2_observer as observer
    from neural_geometry.inkling2_long_context_prompt_family import (
        CONTRACT_CANONICAL_SHA256 as canonical,
        CONTRACT_FILE_SHA256 as file_sha,
        SLIDING_WINDOW_SIZE,
    )

    assert SLIDING_WINDOW_SIZE == observer.SLIDING_WINDOW_SIZE == 1024
    assert TOKENIZER_SHA256 == observer.FROZEN_MODEL_FILES["tokenizer.json"]["sha256"]
    assert CONTRACT_CANONICAL_SHA256 == canonical
    assert CONTRACT_FILE_SHA256 == file_sha
