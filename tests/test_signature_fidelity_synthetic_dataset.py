from __future__ import annotations

import json
from pathlib import Path

import pytest

from neural_geometry.signature_fidelity_baseline_observer import TARGET_LABELS, build_baseline_observer_report
from neural_geometry.signature_fidelity_dataset import validate_signature_fidelity_dataset
from neural_geometry.signature_fidelity_synthetic_dataset import (
    SYNTHETIC_SIGNATURE_FIDELITY_CLAIM_CLASSIFICATION,
    build_synthetic_signature_fidelity_dataset,
    main,
    validate_main,
    validate_synthetic_signature_fidelity_dataset,
)
from neural_geometry.signature_fidelity_split_assignment import validate_split_assigned_dataset


def test_synthetic_signature_fidelity_dataset_is_balanced_metadata_control() -> None:
    dataset = build_synthetic_signature_fidelity_dataset(count_per_label=4, seed="unit-test")
    serialized = json.dumps(dataset, sort_keys=True)
    validation = validate_synthetic_signature_fidelity_dataset(dataset)

    assert dataset["schema_version"] == "sno.signature_fidelity_dataset.v0"
    assert dataset["synthetic_control"]["claim_classification"] == SYNTHETIC_SIGNATURE_FIDELITY_CLAIM_CLASSIFICATION
    assert dataset["row_count"] == 4 * len(TARGET_LABELS)
    assert validation["valid"] is True
    assert validation["label_counts"] == {label: 4 for label in TARGET_LABELS}
    assert validate_signature_fidelity_dataset(dataset)["valid"] is True
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized
    assert ".safetensors" not in serialized


def test_synthetic_signature_fidelity_dataset_can_assign_grouped_splits() -> None:
    dataset = build_synthetic_signature_fidelity_dataset(count_per_label=6, seed="split-test", assign_splits=True)
    validation = validate_synthetic_signature_fidelity_dataset(dataset)
    split_validation = validate_split_assigned_dataset(dataset)
    report = build_baseline_observer_report(dataset)

    assert validation["valid"] is True
    assert validation["split_validation_valid"] is True
    assert split_validation["valid"] is True
    assert "UNASSIGNED" not in {row["split_role"] for row in dataset["rows"]}
    assert report["scope"]["mode"] in {"declared_train_eval_split", "descriptive_all_rows_only"}


def test_synthetic_signature_fidelity_dataset_is_deterministic() -> None:
    first = build_synthetic_signature_fidelity_dataset(count_per_label=3, seed="same")
    second = build_synthetic_signature_fidelity_dataset(count_per_label=3, seed="same")

    assert first["source_registry_sha256"] == second["source_registry_sha256"]
    assert first["rows"] == second["rows"]


def test_synthetic_signature_fidelity_dataset_rejects_tiny_count() -> None:
    with pytest.raises(ValueError, match="count_per_label"):
        build_synthetic_signature_fidelity_dataset(count_per_label=1)


def test_synthetic_signature_fidelity_validator_rejects_missing_label() -> None:
    dataset = build_synthetic_signature_fidelity_dataset(count_per_label=2, seed="bad-label")
    dataset["rows"] = [row for row in dataset["rows"] if row["target"]["label"] != TARGET_LABELS[-1]]
    dataset["row_count"] = len(dataset["rows"])

    validation = validate_synthetic_signature_fidelity_dataset(dataset)

    assert validation["valid"] is False
    assert "missing_label_coverage" in validation["errors"]


def test_synthetic_signature_fidelity_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dataset_path = tmp_path / "synthetic_signature_fidelity_dataset.json"

    main([
        "--repo-root",
        str(Path.cwd()),
        "--output",
        str(dataset_path),
        "--count-per-label",
        "3",
        "--seed",
        "cli-test",
        "--assign-splits",
    ])
    validate_main(["--dataset", str(dataset_path)])

    output = capsys.readouterr().out
    payload = json.loads(dataset_path.read_text())
    assert '"valid": true' in output
    assert payload["row_count"] == 3 * len(TARGET_LABELS)
    assert "split_assignment" in payload
