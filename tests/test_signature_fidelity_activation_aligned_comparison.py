from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from neural_geometry.signature_fidelity_activation_aligned_baseline_observer import (
    ALIGNED_BASELINE_OBSERVER_CLAIM_CLASSIFICATION,
    ALIGNED_BASELINE_OBSERVER_EVIDENCE_CLASS,
    ALIGNED_BASELINE_OBSERVER_SCHEMA_VERSION,
)
from neural_geometry.signature_fidelity_activation_aligned_comparison import (
    ALIGNED_ACTIVATION_COMPARISON_CLAIM_CLASSIFICATION,
    build_aligned_activation_comparison_report,
    main,
    package_main,
    validate_aligned_activation_comparison_package,
    validate_aligned_activation_comparison_report,
    validate_main,
    validate_package_main,
    write_aligned_activation_comparison_package,
)
from neural_geometry.signature_fidelity_activation_aligned_rows import ALIGNED_ROWS_DATASET_CLAIM_CLASSIFICATION
from neural_geometry.signature_fidelity_activation_aligned_rows_contract import ALIGNED_ROWS_OUTPUT_SCHEMA_VERSION
from neural_geometry.signature_fidelity_baseline_observer import (
    BASELINE_OBSERVER_CLAIM_CLASSIFICATION,
    BASELINE_OBSERVER_EVIDENCE_CLASS,
    BASELINE_OBSERVER_SCHEMA_VERSION,
)
from neural_geometry.signature_fidelity_dataset import (
    SIGNATURE_FIDELITY_DATASET_CLAIM_CLASSIFICATION,
    SIGNATURE_FIDELITY_DATASET_SCHEMA_VERSION,
)


LABELS = [
    "current_frame_compatible",
    "ambiguous_frame_compatibility",
    "novel_or_unmodeled_signature",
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


def distribution() -> dict[str, int]:
    return {label: (1 if index < 2 else 0) for index, label in enumerate(LABELS)}


def valid_scope(*, leaky: bool = False, random_split: bool = False) -> dict[str, Any]:
    return {
        "mode": "declared_train_eval_split",
        "split_ready": True,
        "random_row_splits_used": random_split,
        "role_counts": {"METRIC_TRAINING": 2, "PRIMARY_EVALUATION": 2},
        "leakage_group_overlap": ["leaky_group"] if leaky else [],
    }


def metadata_baseline_report(*, labels: list[str] | None = None) -> dict[str, Any]:
    labels = labels or LABELS
    label_distribution = {"reference": {label: distribution().get(label, 0) for label in labels}, "scoring": {label: distribution().get(label, 0) for label in labels}}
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
        "scope": valid_scope(),
        "label_distribution": label_distribution,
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
            "targets are diagnostic OSTR-derived labels, not true latent geometry labels",
            "does not train, calibrate, or certify a neural surrogate observer",
            "does not validate SNO, topology recovery, behavior alignment, H1, H2, steering, or production readiness",
        ],
    }


def aligned_activation_baseline_report(*, labels: list[str] | None = None, random_split: bool = False) -> dict[str, Any]:
    labels = labels or LABELS
    label_distribution = {"reference": {label: distribution().get(label, 0) for label in labels}, "scoring": {label: distribution().get(label, 0) for label in labels}}
    return {
        "schema_version": ALIGNED_BASELINE_OBSERVER_SCHEMA_VERSION,
        "created_at": "2026-01-01T00:00:00Z",
        "evidence_class": ALIGNED_BASELINE_OBSERVER_EVIDENCE_CLASS,
        "claim_classification": ALIGNED_BASELINE_OBSERVER_CLAIM_CLASSIFICATION,
        "source_dataset_schema_version": ALIGNED_ROWS_OUTPUT_SCHEMA_VERSION,
        "source_dataset_claim_classification": ALIGNED_ROWS_DATASET_CLAIM_CLASSIFICATION,
        "source_dataset_id": "aligned_activation_rows_fixture_v0",
        "source_dataset_row_count": 4,
        "dataset_validation_valid": True,
        "scope": valid_scope(random_split=random_split),
        "feature_space": {
            "feature_family_count": 7,
            "feature_count": 24,
            "feature_names": ["activation_norm_summary.mean"],
            "feature_values_rendered": False,
            "raw_feature_vectors_rendered": False,
        },
        "label_distribution": label_distribution,
        "baselines": [
            {"baseline_id": "majority_class", "baseline_kind": "constant", "result": metric_result(accuracy=0.3, macro_f1=0.25, brier=0.7)},
            {"baseline_id": "linear_ridge_ovr_aligned", "baseline_kind": "ridge", "result": metric_result(accuracy=0.75, macro_f1=0.65, brier=0.35)},
            {"baseline_id": "nearest_centroid_activation_aligned", "baseline_kind": "centroid", "result": metric_result(accuracy=0.72, macro_f1=0.62, brier=0.38)},
            {"baseline_id": "abstention_policy", "baseline_kind": "abstain", "result": {"row_count": 4, "abstained_count": 4, "coverage": 0.0}},
        ],
        "negative_controls": [
            {"control_id": "shuffled_labels", "status": "run"},
            {"control_id": "randomized_features", "status": "run"},
            {"control_id": "feature_family_ablation", "status": "run"},
            {"control_id": "split_role_permutation_rejection", "status": "rejected"},
            {"control_id": "metadata_only_baseline_comparison", "status": "required_for_a5f"},
        ],
        "a6_gate": {
            "status": "aligned_baselines_available_neural_training_still_blocked",
            "neural_training_allowed": False,
            "minimum_unblock_condition": "aligned activation baselines must be compared against metadata baselines with grouped splits and negative-control degradation before A6 dry-run neural contracts proceed",
        },
        "decision_boundary": {
            "status": "aligned_activation_simple_baselines_before_comparison",
            "claim_boundary": "runs deterministic baselines over aligned activation aggregate summaries only; does not validate SNO, train a neural observer, or establish activation-backed improvement without the aligned comparison gate",
        },
        "limitations": [
            "aligned activation baseline observer report over aggregate activation rows; not benchmark evidence",
            "targets are diagnostic metadata-transferred signature/fidelity labels, not true latent geometry labels",
            "linear-ridge and nearest-centroid baselines are simple aggregate-feature baselines and do not render weights or raw feature vectors",
            "does not train, calibrate, or certify a neural surrogate observer",
            "does not validate SNO, topology recovery, behavior alignment, H1, H2, steering, or production readiness",
        ],
    }


def test_aligned_activation_comparison_allows_a6_dry_run_contract_when_sources_are_ready() -> None:
    report = build_aligned_activation_comparison_report(
        metadata_baseline_report=metadata_baseline_report(),
        aligned_activation_baseline_report=aligned_activation_baseline_report(),
    )
    validation = validate_aligned_activation_comparison_report(report)

    assert report["schema_version"] == "sno.signature_fidelity_activation_aligned_comparison.v0"
    assert report["claim_classification"] == ALIGNED_ACTIVATION_COMPARISON_CLAIM_CLASSIFICATION
    assert report["label_space"]["comparable"] is True
    assert report["scope"]["grouped_split_ready"] is True
    assert report["a6_gate"]["a6_dry_run_contract_allowed"] is True
    assert report["a6_gate"]["neural_training_allowed"] is False
    assert report["deltas"]["aligned_linear_ridge_vs_metadata_nearest_centroid"]["accuracy_delta"] == pytest.approx(0.2)
    assert validation["valid"] is True


def test_aligned_activation_comparison_validator_rejects_label_mismatch() -> None:
    report = build_aligned_activation_comparison_report(
        metadata_baseline_report=metadata_baseline_report(labels=LABELS),
        aligned_activation_baseline_report=aligned_activation_baseline_report(labels=["aggregate_summary_with_metric_context", "insufficient_evidence"]),
    )
    validation = validate_aligned_activation_comparison_report(report)

    assert report["label_space"]["comparable"] is False
    assert report["a6_gate"]["a6_dry_run_contract_allowed"] is False
    assert validation["valid"] is False
    assert "label_space_must_be_comparable_for_a5f" in validation["errors"]


def test_aligned_activation_comparison_validator_rejects_missing_control_status() -> None:
    aligned = aligned_activation_baseline_report()
    aligned["negative_controls"][0]["status"] = "skipped"
    report = build_aligned_activation_comparison_report(
        metadata_baseline_report=metadata_baseline_report(),
        aligned_activation_baseline_report=aligned,
    )
    validation = validate_aligned_activation_comparison_report(report)

    assert validation["valid"] is False
    assert "required_controls_not_ready" in validation["errors"]


def test_aligned_activation_comparison_validator_rejects_random_split_marker() -> None:
    report = build_aligned_activation_comparison_report(
        metadata_baseline_report=metadata_baseline_report(),
        aligned_activation_baseline_report=aligned_activation_baseline_report(random_split=True),
    )
    validation = validate_aligned_activation_comparison_report(report)

    assert validation["valid"] is False
    assert "grouped_split_not_ready" in validation["errors"]


def test_aligned_activation_comparison_validator_rejects_raw_payload_markers() -> None:
    report = build_aligned_activation_comparison_report(
        metadata_baseline_report=metadata_baseline_report(),
        aligned_activation_baseline_report=aligned_activation_baseline_report(),
    )
    report["hidden_states"] = [[1.0, 2.0]]
    validation = validate_aligned_activation_comparison_report(report)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "hidden_states" in validation["prohibited_key_paths"]


def test_aligned_activation_comparison_package_contains_a6_gate(tmp_path: Path) -> None:
    report = build_aligned_activation_comparison_report(
        metadata_baseline_report=metadata_baseline_report(),
        aligned_activation_baseline_report=aligned_activation_baseline_report(),
    )
    paths = write_aligned_activation_comparison_package(report, tmp_path)
    validation = validate_aligned_activation_comparison_package(tmp_path)
    summary = Path(paths["summary"]).read_text()
    manifest = json.loads(Path(paths["manifest"]).read_text())

    assert validation["valid"] is True
    assert "## A6 Gate" in summary
    assert "a5f_aligned_comparison_ready_for_a6_dry_run_contract" in summary
    assert manifest["validation_valid"] is True
    assert set(manifest["files"]) == {"aligned_activation_comparison_report", "validation", "summary"}


def test_aligned_activation_comparison_package_validator_rejects_manifest_hash_drift(tmp_path: Path) -> None:
    report = build_aligned_activation_comparison_report(
        metadata_baseline_report=metadata_baseline_report(),
        aligned_activation_baseline_report=aligned_activation_baseline_report(),
    )
    write_aligned_activation_comparison_package(report, tmp_path)
    (tmp_path / "summary.md").write_text("# Signature/Fidelity Aligned Activation Comparison Package\nmutated\n")

    validation = validate_aligned_activation_comparison_package(tmp_path)

    assert validation["valid"] is False
    assert "invalid_manifest_sha256_summary" in validation["errors"]


def test_aligned_activation_comparison_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    metadata_path = tmp_path / "metadata_baseline_report.json"
    aligned_path = tmp_path / "aligned_activation_baseline_report.json"
    comparison_path = tmp_path / "aligned_activation_comparison_report.json"
    metadata_path.write_text(json.dumps(metadata_baseline_report(), indent=2, sort_keys=True) + "\n")
    aligned_path.write_text(json.dumps(aligned_activation_baseline_report(), indent=2, sort_keys=True) + "\n")

    main([
        "--repo-root",
        str(Path.cwd()),
        "--metadata-baseline-report",
        str(metadata_path),
        "--aligned-activation-baseline-report",
        str(aligned_path),
        "--output",
        str(comparison_path),
    ])
    validate_main(["--report", str(comparison_path)])

    output = capsys.readouterr().out
    payload = json.loads(comparison_path.read_text())
    assert '"valid": true' in output
    assert payload["a6_gate"]["a6_dry_run_contract_allowed"] is True


def test_aligned_activation_comparison_package_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    metadata_path = tmp_path / "metadata_baseline_report.json"
    aligned_path = tmp_path / "aligned_activation_baseline_report.json"
    package_dir = tmp_path / "aligned_activation_comparison_package"
    metadata_path.write_text(json.dumps(metadata_baseline_report(), indent=2, sort_keys=True) + "\n")
    aligned_path.write_text(json.dumps(aligned_activation_baseline_report(), indent=2, sort_keys=True) + "\n")

    package_main([
        "--repo-root",
        str(Path.cwd()),
        "--metadata-baseline-report",
        str(metadata_path),
        "--aligned-activation-baseline-report",
        str(aligned_path),
        "--output-dir",
        str(package_dir),
    ])
    validate_package_main(["--report-dir", str(package_dir)])

    output = capsys.readouterr().out
    assert '"valid": true' in output
    assert (package_dir / "manifest.json").exists()
