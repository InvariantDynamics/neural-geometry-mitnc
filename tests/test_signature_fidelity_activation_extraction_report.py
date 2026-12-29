from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from neural_geometry.cyclic_benchmark_gates import load_json
from neural_geometry.signature_fidelity_activation_extraction_report import (
    ACTIVATION_EXTRACTION_REPORT_CLAIM_CLASSIFICATION,
    build_activation_extraction_report,
    package_main,
    load_behavior_rows,
    main,
    validate_activation_extraction_report_package,
    validate_activation_extraction_report,
    validate_main,
    validate_package_main,
    write_activation_extraction_report_package,
)
from neural_geometry.signature_fidelity_activation_extractor_contract import build_activation_extractor_contract
from neural_geometry.signature_fidelity_activation_manifest import build_activation_dataset_manifest
from neural_geometry.smoke_gpt2 import sha256_file


CONTRACT_ROOT = Path("protocols/benchmark_contracts")


def activation_dataset_manifest() -> dict[str, object]:
    activation_manifest = load_json(CONTRACT_ROOT / "cyclic_weekday_month_activation_manifest_v0.json")
    behavior_manifest = load_json(CONTRACT_ROOT / "cyclic_weekday_month_behavior_manifest_v0.json")
    metric_bundle_manifest = load_json(CONTRACT_ROOT / "cyclic_weekday_month_metric_bundle_manifest_v0.json")
    return build_activation_dataset_manifest(
        activation_manifest=activation_manifest,
        behavior_manifest=behavior_manifest,
        metric_bundle_manifest=metric_bundle_manifest,
    )


def extractor_contract() -> dict[str, object]:
    return build_activation_extractor_contract(activation_dataset_manifest())


def behavior_rows() -> list[dict[str, object]]:
    return [
        {
            "schema_version": "sno.cyclic_benchmark_behavior_row.v0",
            "prompt_set_id": "weekdays_v0",
            "prompt_id": "weekday_monday_v0",
            "prompt_text_persisted": False,
            "top_tokens": [{"token_id": 1, "token_text": " Monday", "probability": 0.9}],
        },
        {
            "schema_version": "sno.cyclic_benchmark_behavior_row.v0",
            "prompt_set_id": "weekdays_v0",
            "prompt_id": "weekday_tuesday_v0",
            "prompt_text_persisted": False,
            "top_tokens": [{"token_id": 2, "token_text": " Tuesday", "probability": 0.8}],
        },
    ]


def metric_bundle() -> dict[str, object]:
    return {
        "schema_version": "sno.cyclic_benchmark_metric_bundle_payload.v0",
        "metric_families": ["projection_shadow", "structural_observability"],
        "distance_summaries_by_prompt_set": {
            "weekdays_v0": [
                {
                    "layer_index": 12,
                    "state_shape": [2, 3],
                    "source_state_shape": [2, 3],
                    "source_prompt_count": 2,
                    "distance_unit_count": 2,
                    "pair_count": 1,
                    "structure_neighbor_pair_count": 1,
                    "non_neighbor_pair_count": 0,
                    "structure_neighbor_cosine_distance_mean": 0.2,
                    "non_neighbor_cosine_distance_mean": 0.3,
                    "structure_neighbor_euclidean_distance_mean": 1.0,
                    "non_neighbor_euclidean_distance_mean": 1.2,
                    "cosine_distance_matrix": [[0.0, 0.2], [0.2, 0.0]],
                    "euclidean_distance_matrix": [[0.0, 1.0], [1.0, 0.0]],
                }
            ]
        },
    }


def state_tensors() -> dict[str, torch.Tensor]:
    return {
        "weekdays_v0__layer_12__distance_unit_final_token": torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
        "weekdays_v0__layer_12__source_final_token": torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
    }


def write_payloads(tmp_path: Path) -> tuple[Path, Path, Path]:
    state_path = tmp_path / "final_token_layers_12_24.safetensors"
    behavior_path = tmp_path / "final_token_layers_12_24.jsonl"
    metric_path = tmp_path / "metric_bundle.json"
    save_file(state_tensors(), state_path)
    behavior_path.write_text("".join(json.dumps(row, sort_keys=True) + "\n" for row in behavior_rows()))
    metric_path.write_text(json.dumps(metric_bundle(), indent=2, sort_keys=True) + "\n")
    return state_path, behavior_path, metric_path


def activation_extraction_report(tmp_path: Path) -> dict[str, object]:
    state_path, behavior_path, metric_path = write_payloads(tmp_path)
    return build_activation_extraction_report(
        contract=extractor_contract(),
        activation_dataset_manifest=activation_dataset_manifest(),
        state_tensors=state_tensors(),
        behavior_rows=load_behavior_rows(behavior_path),
        metric_bundle=load_json(metric_path),
        state_tensor_payload_sha256=sha256_file(state_path),
        behavior_payload_sha256=sha256_file(behavior_path),
        metric_bundle_payload_sha256=sha256_file(metric_path),
    )


def test_activation_extraction_report_emits_metadata_safe_summaries(tmp_path: Path) -> None:
    state_path, behavior_path, metric_path = write_payloads(tmp_path)
    manifest = activation_dataset_manifest()
    contract = extractor_contract()
    report = build_activation_extraction_report(
        contract=contract,
        activation_dataset_manifest=manifest,
        state_tensors=state_tensors(),
        behavior_rows=load_behavior_rows(behavior_path),
        metric_bundle=load_json(metric_path),
        state_tensor_payload_sha256=sha256_file(state_path),
        behavior_payload_sha256=sha256_file(behavior_path),
        metric_bundle_payload_sha256=sha256_file(metric_path),
    )
    validation = validate_activation_extraction_report(report, contract=contract, activation_dataset_manifest=manifest)
    serialized = json.dumps(report, sort_keys=True)

    assert report["schema_version"] == "sno.signature_fidelity_activation_extraction_report.v0"
    assert report["claim_classification"] == ACTIVATION_EXTRACTION_REPORT_CLAIM_CLASSIFICATION
    assert report["summary_row_count"] == 2
    assert report["payload_boundary"]["input_paths_rendered"] is False
    assert report["payload_boundary"]["raw_tensor_values_rendered"] is False
    assert report["payload_boundary"]["behavior_tokens_rendered"] is False
    assert report["payload_boundary"]["metric_distance_matrices_rendered"] is False
    assert validation["valid"] is True
    assert "top_tokens" not in serialized
    assert "prompt_text" not in serialized
    assert "cosine_distance_matrix" not in serialized
    assert ".safetensors" not in serialized
    assert ".jsonl" not in serialized


def test_activation_extraction_report_rejects_source_contract_drift(tmp_path: Path) -> None:
    state_path, behavior_path, metric_path = write_payloads(tmp_path)
    manifest = activation_dataset_manifest()
    contract = extractor_contract()
    report = build_activation_extraction_report(
        contract=contract,
        activation_dataset_manifest=manifest,
        state_tensors=state_tensors(),
        behavior_rows=load_behavior_rows(behavior_path),
        metric_bundle=load_json(metric_path),
        state_tensor_payload_sha256=sha256_file(state_path),
        behavior_payload_sha256=sha256_file(behavior_path),
        metric_bundle_payload_sha256=sha256_file(metric_path),
    )
    drifted = dict(contract)
    drifted["contract_id"] = "wrong"

    validation = validate_activation_extraction_report(report, contract=drifted, activation_dataset_manifest=manifest)

    assert validation["valid"] is False
    assert "source_contract_id_mismatch" in validation["errors"]


def test_activation_extraction_report_rejects_payload_rendering_flags(tmp_path: Path) -> None:
    state_path, behavior_path, metric_path = write_payloads(tmp_path)
    manifest = activation_dataset_manifest()
    contract = extractor_contract()
    report = build_activation_extraction_report(
        contract=contract,
        activation_dataset_manifest=manifest,
        state_tensors=state_tensors(),
        behavior_rows=load_behavior_rows(behavior_path),
        metric_bundle=load_json(metric_path),
        state_tensor_payload_sha256=sha256_file(state_path),
        behavior_payload_sha256=sha256_file(behavior_path),
        metric_bundle_payload_sha256=sha256_file(metric_path),
    )
    report["payload_boundary"]["input_paths_rendered"] = True
    report["payload_boundary"]["raw_tensor_values_rendered"] = True

    validation = validate_activation_extraction_report(report)

    assert validation["valid"] is False
    assert "input_paths_rendered_must_be_false" in validation["errors"]
    assert "raw_tensor_values_rendered_must_be_false" in validation["errors"]


def test_activation_extraction_report_rejects_raw_payload_markers(tmp_path: Path) -> None:
    state_path, behavior_path, metric_path = write_payloads(tmp_path)
    manifest = activation_dataset_manifest()
    contract = extractor_contract()
    report = build_activation_extraction_report(
        contract=contract,
        activation_dataset_manifest=manifest,
        state_tensors=state_tensors(),
        behavior_rows=load_behavior_rows(behavior_path),
        metric_bundle=load_json(metric_path),
        state_tensor_payload_sha256=sha256_file(state_path),
        behavior_payload_sha256=sha256_file(behavior_path),
        metric_bundle_payload_sha256=sha256_file(metric_path),
    )
    report["hidden_states"] = [[1.0, 2.0]]

    validation = validate_activation_extraction_report(report)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "hidden_states" in validation["prohibited_key_paths"]


def test_activation_extraction_report_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    state_path, behavior_path, metric_path = write_payloads(tmp_path)
    manifest_path = tmp_path / "activation_dataset_manifest.json"
    contract_path = tmp_path / "activation_extractor_contract.json"
    report_path = tmp_path / "activation_extraction_report.json"
    manifest = activation_dataset_manifest()
    contract = build_activation_extractor_contract(manifest)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True))
    contract_path.write_text(json.dumps(contract, indent=2, sort_keys=True))

    main([
        "--repo-root",
        str(Path.cwd()),
        "--contract",
        str(contract_path),
        "--activation-dataset-manifest",
        str(manifest_path),
        "--state-tensor-payload",
        str(state_path),
        "--behavior-payload",
        str(behavior_path),
        "--metric-bundle-payload",
        str(metric_path),
        "--output",
        str(report_path),
    ])
    validate_main([
        "--report",
        str(report_path),
        "--contract",
        str(contract_path),
        "--activation-dataset-manifest",
        str(manifest_path),
    ])

    payload = json.loads(report_path.read_text())
    captured = capsys.readouterr().out
    assert '"valid": true' in captured
    assert payload["decision_boundary"]["status"] == "payload_read_metadata_safe_summary_only"


def test_activation_extraction_report_package_writes_review_bundle(tmp_path: Path) -> None:
    report = activation_extraction_report(tmp_path)
    package_dir = tmp_path / "package"

    paths = write_activation_extraction_report_package(report, package_dir)
    validation = validate_activation_extraction_report_package(package_dir)

    assert set(paths) == {"report", "summary", "validation", "manifest"}
    assert (package_dir / "report.json").exists()
    assert (package_dir / "report.md").exists()
    assert (package_dir / "validation.json").exists()
    assert (package_dir / "manifest.json").exists()
    assert validation["valid"] is True
    manifest = json.loads((package_dir / "manifest.json").read_text())
    markdown = (package_dir / "report.md").read_text()
    assert manifest["raw_payload_content_packaged"] is False
    assert "Source contract ID" in markdown
    assert "Source activation dataset manifest ID" in markdown
    assert "Raw payload content packaged: `false`" in markdown
    assert "not benchmark evidence" in markdown
    assert ".safetensors" not in markdown
    assert ".jsonl" not in markdown


def test_activation_extraction_report_package_rejects_raw_markdown_marker(tmp_path: Path) -> None:
    report = activation_extraction_report(tmp_path)
    package_dir = tmp_path / "package"
    write_activation_extraction_report_package(report, package_dir)
    markdown_path = package_dir / "report.md"
    markdown_path.write_text(markdown_path.read_text() + "\ncosine_distance_matrix\n")

    validation = validate_activation_extraction_report_package(package_dir)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "cosine_distance_matrix" in validation["prohibited_substrings_present"]


def test_activation_extraction_report_package_rejects_invalid_source_report(tmp_path: Path) -> None:
    report = activation_extraction_report(tmp_path)
    report["claim_classification"] = "benchmark_evidence"
    package_dir = tmp_path / "package"
    write_activation_extraction_report_package(report, package_dir)

    validation = validate_activation_extraction_report_package(package_dir)

    assert validation["valid"] is False
    assert "source_report_invalid" in validation["errors"]
    assert "manifest_validation_not_valid" in validation["errors"]


def test_activation_extraction_report_package_rejects_missing_manifest_file(tmp_path: Path) -> None:
    report = activation_extraction_report(tmp_path)
    package_dir = tmp_path / "package"
    write_activation_extraction_report_package(report, package_dir)
    (package_dir / "manifest.json").unlink()

    with pytest.raises(ValueError, match="missing manifest.json"):
        validate_activation_extraction_report_package(package_dir)


def test_activation_extraction_report_package_cli_writes_and_validates(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    report_path = tmp_path / "activation_extraction_report.json"
    package_dir = tmp_path / "package"
    report_path.write_text(json.dumps(activation_extraction_report(tmp_path), indent=2, sort_keys=True))

    package_main(["--repo-root", str(Path.cwd()), "--report", str(report_path), "--output-dir", str(package_dir)])
    validate_package_main(["--report-dir", str(package_dir)])

    captured = capsys.readouterr().out
    assert '"schema_version": "sno.signature_fidelity_activation_extraction_report_package_validation.v0"' in captured
    assert '"valid": true' in captured
