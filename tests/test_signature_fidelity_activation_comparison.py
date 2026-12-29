from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from neural_geometry.signature_fidelity_activation_baseline_observer import (
    ACTIVATION_BASELINE_OBSERVER_CLAIM_CLASSIFICATION,
    ACTIVATION_BASELINE_OBSERVER_EVIDENCE_CLASS,
    ACTIVATION_BASELINE_OBSERVER_SCHEMA_VERSION,
)
from neural_geometry.signature_fidelity_activation_comparison import (
    ACTIVATION_COMPARISON_CLAIM_CLASSIFICATION,
    build_activation_comparison_report,
    main,
    package_main,
    validate_activation_comparison_package,
    validate_activation_comparison_report,
    validate_main,
    validate_package_main,
    write_activation_comparison_package,
)
from neural_geometry.signature_fidelity_activation_rows import ACTIVATION_ROWS_CLAIM_CLASSIFICATION
from neural_geometry.signature_fidelity_activation_rows_contract import ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION
from neural_geometry.signature_fidelity_baseline_observer import (
    BASELINE_OBSERVER_CLAIM_CLASSIFICATION,
    BASELINE_OBSERVER_EVIDENCE_CLASS,
    BASELINE_OBSERVER_SCHEMA_VERSION,
)
from neural_geometry.signature_fidelity_dataset import (
    SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
    SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
)


METADATA_LABELS = [
    "current_frame_compatible",
    "ambiguous_frame_compatibility",
    "novel_or_unmodeled_signature",
    "insufficient_evidence",
]

ACTIVATION_LABELS = [
    "aggregate_summary_with_metric_context",
    "aggregate_summary_without_metric_context",
    "insufficient_evidence",
]


def metric_result(*, row_count: int = 4, accuracy: float = 0.5, macro_f1: float = 0.4, brier: float = 0.6) -> dict[str, Any]:
    return {
        "row_count": row_count,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "mean_confidence": 0.7,
        "multiclass_brier_score": brier,
        "confusion_matrix": {},
    }


def distribution(labels: list[str]) -> dict[str, int]:
    return {label: (1 if index < 2 else 0) for index, label in enumerate(labels)}


def metadata_baseline_report(*, labels: list[str] | None = None) -> dict[str, Any]:
    labels = labels or METADATA_LABELS
    return {
        "schema_version": BASELINE_OBSERVER_SCHEMA_VERSION,
        "created_at": "2026-01-01T00:00:00Z",
        "evidence_class": BASELINE_OBSERVER_EVIDENCE_CLASS,
        "claim_classification": BASELINE_OBSERVER_CLAIM_CLASSIFICATION,
        "source_dataset_schema_version": SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
        "source_dataset_claim_classification": SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
        "source_dataset_id": "metadata_dataset_fixture_v0",
        "source_dataset_row_count": 4,
        "dataset_validation_valid": True,
        "scope": {
            "mode": "declared_train_eval_split",
            "split_ready": True,
            "random_row_splits_used": False,
            "role_counts": {"METRIC_TRAINING": 2, "PRIMARY_EVALUATION": 2},
            "leakage_group_overlap": [],
        },
        "label_distribution": {"reference": distribution(labels), "scoring": distribution(labels)},
        "baselines": [
            {"baseline_id": "majority_class", "baseline_kind": "constant", "result": metric_result(accuracy=0.25, macro_f1=0.2, brier=0.8)},
            {"baseline_id": "scalar_threshold", "baseline_kind": "heuristic", "result": metric_result(accuracy=0.5, macro_f1=0.4, brier=0.6)},
            {"baseline_id": "nearest_centroid_metadata", "baseline_kind": "centroid", "result": metric_result(accuracy=0.55, macro_f1=0.45, brier=0.55)},
        ],
        "negative_controls": [
            {"control_id": "shuffled_labels", "status": "run"},
            {"control_id": "randomized_features", "status": "run"},
        ],
        "limitations": [
            "metadata-only baseline observer report over signature/fidelity rows; not benchmark evidence",
            "does not train, calibrate, or certify a neural surrogate observer",
            "does not validate SNO, topology recovery, behavior alignment, H1, H2, steering, or production readiness",
        ],
    }


def activation_baseline_report(*, labels: list[str] | None = None) -> dict[str, Any]:
    labels = labels or ACTIVATION_LABELS
    return {
        "schema_version": ACTIVATION_BASELINE_OBSERVER_SCHEMA_VERSION,
        "created_at": "2026-01-01T00:00:00Z",
        "evidence_class": ACTIVATION_BASELINE_OBSERVER_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_BASELINE_OBSERVER_CLAIM_CLASSIFICATION,
        "source_dataset_schema_version": ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION,
        "source_dataset_claim_classification": ACTIVATION_ROWS_CLAIM_CLASSIFICATION,
        "source_dataset_id": "activation_rows_fixture_v0",
        "source_dataset_row_count": 4,
        "dataset_validation_valid": True,
        "scope": {
            "mode": "declared_train_eval_split",
            "split_ready": True,
            "random_row_splits_used": False,
            "role_counts": {"METRIC_TRAINING": 2, "PRIMARY_EVALUATION": 2},
            "leakage_group_overlap": [],
        },
        "feature_space": {
            "feature_family_count": 7,
            "feature_count": 24,
            "feature_names": ["activation_norm_summary.mean"],
            "feature_values_rendered": False,
            "raw_feature_vectors_rendered": False,
        },
        "label_distribution": {"reference": distribution(labels), "scoring": distribution(labels)},
        "baselines": [
            {"baseline_id": "majority_class", "baseline_kind": "constant", "result": metric_result(accuracy=0.3, macro_f1=0.25, brier=0.7)},
            {"baseline_id": "scalar_threshold", "baseline_kind": "heuristic", "result": metric_result(accuracy=0.7, macro_f1=0.6, brier=0.4)},
            {"baseline_id": "linear_ridge_ovr", "baseline_kind": "ridge", "result": metric_result(accuracy=0.75, macro_f1=0.65, brier=0.35)},
            {"baseline_id": "nearest_centroid_activation", "baseline_kind": "centroid", "result": metric_result(accuracy=0.72, macro_f1=0.62, brier=0.38)},
            {"baseline_id": "abstention_policy", "baseline_kind": "abstain", "result": {"row_count": 4, "abstained_count": 4}},
        ],
        "negative_controls": [
            {"control_id": "shuffled_labels", "status": "run"},
            {"control_id": "randomized_features", "status": "run"},
            {"control_id": "feature_family_ablation", "status": "run"},
            {"control_id": "split_role_permutation_rejection", "status": "rejected"},
            {"control_id": "metadata_only_baseline_comparison", "status": "deferred_to_A5"},
        ],
        "limitations": [
            "activation-backed baseline observer report over aggregate activation rows; not benchmark evidence",
            "does not train, calibrate, or certify a neural surrogate observer",
            "does not validate SNO, topology recovery, behavior alignment, H1, H2, steering, or production readiness",
        ],
    }


def test_activation_comparison_blocks_mismatched_label_spaces() -> None:
    report = build_activation_comparison_report(
        metadata_baseline_report=metadata_baseline_report(),
        activation_baseline_report=activation_baseline_report(),
    )
    validation = validate_activation_comparison_report(report)

    assert report["schema_version"] == "sno.signature_fidelity_activation_comparison.v0"
    assert report["claim_classification"] == ACTIVATION_COMPARISON_CLAIM_CLASSIFICATION
    assert report["source_validations"] == {"metadata_baseline_valid": True, "activation_baseline_valid": True}
    assert report["label_space"]["comparable"] is False
    assert report["decision_boundary"]["status"] == "blocked_label_space_mismatch"
    assert report["deltas"]["comparison_blocked_reason"] == "label_space_mismatch"
    assert validation["valid"] is True


def test_activation_comparison_computes_deltas_when_label_spaces_match() -> None:
    report = build_activation_comparison_report(
        metadata_baseline_report=metadata_baseline_report(labels=ACTIVATION_LABELS),
        activation_baseline_report=activation_baseline_report(labels=ACTIVATION_LABELS),
    )

    scalar_delta = report["deltas"]["activation_scalar_vs_metadata_scalar"]
    ridge_delta = report["deltas"]["activation_linear_ridge_vs_metadata_nearest_centroid"]

    assert report["label_space"]["comparable"] is True
    assert report["decision_boundary"]["status"] == "diagnostic_comparison_available"
    assert scalar_delta["accuracy_delta"] == pytest.approx(0.2)
    assert ridge_delta["brier_delta"] == pytest.approx(-0.2)
    assert validate_activation_comparison_report(report)["valid"] is True


def test_activation_comparison_validator_rejects_invalid_source_report() -> None:
    metadata = metadata_baseline_report()
    metadata["schema_version"] = "invalid"
    report = build_activation_comparison_report(metadata_baseline_report=metadata, activation_baseline_report=activation_baseline_report())
    validation = validate_activation_comparison_report(report)

    assert validation["valid"] is False
    assert "invalid_metadata_baseline_schema_version" in validation["errors"]
    assert "source_report_validation_not_valid" in validation["errors"]


def test_activation_comparison_validator_rejects_raw_payload_markers() -> None:
    report = build_activation_comparison_report(
        metadata_baseline_report=metadata_baseline_report(),
        activation_baseline_report=activation_baseline_report(),
    )
    report["prompt_text"] = "raw prompt should not appear"
    validation = validate_activation_comparison_report(report)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "prompt_text" in validation["prohibited_key_paths"]


def test_activation_comparison_package_contains_manifest_and_summary(tmp_path: Path) -> None:
    report = build_activation_comparison_report(
        metadata_baseline_report=metadata_baseline_report(),
        activation_baseline_report=activation_baseline_report(),
    )
    paths = write_activation_comparison_package(report, tmp_path)
    validation = validate_activation_comparison_package(tmp_path)
    summary = Path(paths["summary"]).read_text()
    manifest = json.loads(Path(paths["manifest"]).read_text())

    assert validation["valid"] is True
    assert Path(paths["activation_comparison_report"]).exists()
    assert Path(paths["validation"]).exists()
    assert Path(paths["summary"]).exists()
    assert Path(paths["manifest"]).exists()
    assert "## Label Space" in summary
    assert "blocked_label_space_mismatch" in summary
    assert manifest["validation_valid"] is True
    assert set(manifest["files"]) == {"activation_comparison_report", "validation", "summary"}


def test_activation_comparison_package_validator_rejects_manifest_hash_drift(tmp_path: Path) -> None:
    report = build_activation_comparison_report(
        metadata_baseline_report=metadata_baseline_report(),
        activation_baseline_report=activation_baseline_report(),
    )
    write_activation_comparison_package(report, tmp_path)
    (tmp_path / "summary.md").write_text("# Signature/Fidelity Activation Comparison Package\nmutated\n")

    validation = validate_activation_comparison_package(tmp_path)

    assert validation["valid"] is False
    assert "invalid_manifest_sha256_summary" in validation["errors"]


def test_activation_comparison_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    metadata_path = tmp_path / "metadata_baseline_report.json"
    activation_path = tmp_path / "activation_baseline_report.json"
    comparison_path = tmp_path / "activation_comparison_report.json"
    metadata_path.write_text(json.dumps(metadata_baseline_report(), indent=2, sort_keys=True) + "\n")
    activation_path.write_text(json.dumps(activation_baseline_report(), indent=2, sort_keys=True) + "\n")

    main([
        "--repo-root",
        str(Path.cwd()),
        "--metadata-baseline-report",
        str(metadata_path),
        "--activation-baseline-report",
        str(activation_path),
        "--output",
        str(comparison_path),
    ])
    validate_main(["--report", str(comparison_path)])

    output = capsys.readouterr().out
    payload = json.loads(comparison_path.read_text())
    assert '"valid": true' in output
    assert payload["decision_boundary"]["status"] == "blocked_label_space_mismatch"


def test_activation_comparison_package_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    metadata_path = tmp_path / "metadata_baseline_report.json"
    activation_path = tmp_path / "activation_baseline_report.json"
    package_dir = tmp_path / "activation_comparison_package"
    metadata_path.write_text(json.dumps(metadata_baseline_report(), indent=2, sort_keys=True) + "\n")
    activation_path.write_text(json.dumps(activation_baseline_report(), indent=2, sort_keys=True) + "\n")

    package_main([
        "--repo-root",
        str(Path.cwd()),
        "--metadata-baseline-report",
        str(metadata_path),
        "--activation-baseline-report",
        str(activation_path),
        "--output-dir",
        str(package_dir),
    ])
    validate_package_main(["--report-dir", str(package_dir)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert (package_dir / "manifest.json").exists()
