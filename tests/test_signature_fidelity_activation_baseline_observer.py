from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from neural_geometry.signature_fidelity_activation_baseline_observer import (
    ACTIVATION_BASELINE_OBSERVER_CLAIM_CLASSIFICATION,
    build_activation_baseline_observer_report,
    main,
    validate_activation_baseline_observer_report,
    validate_main,
)
from neural_geometry.signature_fidelity_activation_extractor_contract import REQUIRED_FEATURE_FAMILIES
from neural_geometry.signature_fidelity_activation_rows import (
    ACTIVATION_ROWS_CLAIM_CLASSIFICATION,
    ACTIVATION_ROWS_EVIDENCE_CLASS,
    TARGET_LABELS,
    leakage_group_id,
    stable_hash,
)
from neural_geometry.signature_fidelity_activation_rows_contract import (
    ACTIVATION_ROWS_CONTRACT_CLAIM_CLASSIFICATION,
    ACTIVATION_ROWS_CONTRACT_SCHEMA_VERSION,
    ACTIVATION_ROWS_FEATURE_FAMILY_VERSION,
    ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION,
    REQUIRED_LEAKAGE_GROUP_FIELDS,
    REQUIRED_ROW_IDENTITY_FIELDS,
)
from neural_geometry.signature_fidelity_dataset import ALLOWED_SPLIT_ROLES


def numeric_summary(mean: float) -> dict[str, Any]:
    return {"count": 2, "mean": mean, "std": 0.05, "min": mean - 0.1, "max": mean + 0.1}


def metric_context(present: bool) -> dict[str, Any]:
    if not present:
        return {}
    return {
        "state_shape": [2, 3],
        "source_state_shape": [2, 3],
        "source_prompt_count": 2,
        "distance_unit_count": 2,
        "pair_count": 1,
        "structure_neighbor_pair_count": 1,
        "non_neighbor_pair_count": 0,
        "cosine_neighbor_mean": 0.2,
        "cosine_non_neighbor_mean": 0.3,
        "euclidean_neighbor_mean": 1.0,
        "euclidean_non_neighbor_mean": 1.2,
    }


def feature_values(*, metric_context_present: bool, mean: float) -> dict[str, Any]:
    return {
        "activation_norm_summary": numeric_summary(mean),
        "activation_centering_summary": {
            "centroid_norm": mean / 2,
            "mean_abs_centered_coordinate": 0.25,
        },
        "pairwise_distance_summary": {
            "pair_count": 1,
            "cosine_distance_summary": numeric_summary(0.2),
            "euclidean_distance_summary": numeric_summary(1.0),
        },
        "neighborhood_preservation_summary": metric_context(metric_context_present),
        "declared_edge_distance_summary": metric_context(metric_context_present),
        "behavior_hit_rate_summary": {
            "row_count": 2,
            "prompt_set_count": 1,
            "by_prompt_set": {
                "fixture_prompt_set": {
                    "row_count": 2,
                    "choice_payload_row_count": 2,
                    "text_persisted_false_count": 2,
                    "first_choice_probability_summary": numeric_summary(0.85),
                }
            },
        },
        "metric_bundle_gate_summary": {
            "metric_family_count": 2,
            "distance_summary_prompt_set_count": 1,
            "distance_summary_layer_count": 1,
        },
    }


def row(*, split_role: str, prompt_set_key: str, metric_context_present: bool, label: str, mean: float) -> dict[str, Any]:
    identity = {
        "source_activation_extraction_report_id": "activation_extraction_report_fixture_v0",
        "source_extractor_contract_id": "activation_extractor_contract_fixture_v0",
        "source_activation_dataset_manifest_id": "activation_dataset_manifest_fixture_v0",
        "benchmark_id": "cyclic_weekday_month_local_benchmark_v0",
        "run_manifest_id": "cyclic_weekday_month_run_manifest_v0",
        "split_manifest_id": "cyclic_weekday_month_split_manifest_v0",
        "split_role": split_role,
        "model_key": "pythia-fixture",
        "prompt_set_key": prompt_set_key,
        "layer_index": 12,
        "unit_scope": "distance_unit_state_summary",
        "feature_family_version": ACTIVATION_ROWS_FEATURE_FAMILY_VERSION,
    }
    provenance_hash = stable_hash({field: identity.get(field) for field in REQUIRED_ROW_IDENTITY_FIELDS})
    return {
        "row_id": f"signature_fidelity_activation_row_{provenance_hash[:16]}",
        "row_provenance_hash": provenance_hash,
        "leakage_group_id": leakage_group_id(identity),
        **identity,
        "feature_family_values": feature_values(metric_context_present=metric_context_present, mean=mean),
        "target": {
            "target_name": "diagnostic_activation_summary_readiness_class",
            "target_kind": "diagnostic_label_from_failure_taxonomy_feature_coverage",
            "label": label,
            "label_source": "fixture aggregate feature coverage",
            "not_ground_truth": True,
        },
        "uncertainty": {
            "confidence": "very_low",
            "abstain_from_authority": True,
            "summary_only": True,
            "metric_context_present": metric_context_present,
            "reason": "fixture diagnostic readiness label only",
        },
        "claim_classification": ACTIVATION_ROWS_CLAIM_CLASSIFICATION,
    }


def sample_dataset(*, leaky_split: bool = False) -> dict[str, Any]:
    eval_prompt = "train_metric_context" if leaky_split else "eval_metric_context"
    rows = [
        row(
            split_role="METRIC_TRAINING",
            prompt_set_key="train_metric_context",
            metric_context_present=True,
            label="aggregate_summary_with_metric_context",
            mean=1.0,
        ),
        row(
            split_role="METRIC_TRAINING",
            prompt_set_key="train_without_metric_context",
            metric_context_present=False,
            label="aggregate_summary_without_metric_context",
            mean=0.7,
        ),
        row(
            split_role="PRIMARY_EVALUATION",
            prompt_set_key=eval_prompt,
            metric_context_present=True,
            label="aggregate_summary_with_metric_context",
            mean=1.1,
        ),
        row(
            split_role="PRIMARY_EVALUATION",
            prompt_set_key="eval_without_metric_context",
            metric_context_present=False,
            label="aggregate_summary_without_metric_context",
            mean=0.8,
        ),
    ]
    return {
        "schema_version": ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION,
        "created_at": "2026-01-01T00:00:00Z",
        "evidence_class": ACTIVATION_ROWS_EVIDENCE_CLASS,
        "claim_classification": ACTIVATION_ROWS_CLAIM_CLASSIFICATION,
        "dataset_id": "signature_fidelity_activation_rows_fixture_v0",
        "source_activation_rows_contract_id": "activation_rows_contract_fixture_v0",
        "source_activation_rows_contract_schema_version": ACTIVATION_ROWS_CONTRACT_SCHEMA_VERSION,
        "source_activation_rows_contract_claim_classification": ACTIVATION_ROWS_CONTRACT_CLAIM_CLASSIFICATION,
        "source_activation_extraction_report_id": "activation_extraction_report_fixture_v0",
        "source_activation_extraction_report_schema_version": "sno.signature_fidelity_activation_extraction_report.v0",
        "source_activation_extraction_report_claim_classification": "activation_extraction_report_not_benchmark_claim",
        "source_activation_extraction_report_package_schema_version": "sno.signature_fidelity_activation_extraction_report_package.v0",
        "source_activation_extraction_report_package_claim_classification": "activation_extraction_report_package_not_benchmark_claim",
        "row_count": len(rows),
        "feature_family_version": ACTIVATION_ROWS_FEATURE_FAMILY_VERSION,
        "feature_families": sorted(REQUIRED_FEATURE_FAMILIES),
        "target_definition": {
            "target_name": "diagnostic_activation_summary_readiness_class",
            "target_kind": "diagnostic_label_from_failure_taxonomy_feature_coverage",
            "allowed_labels": TARGET_LABELS,
            "label_source": "fixture aggregate feature coverage",
            "not_ground_truth": True,
        },
        "split_policy": {
            "split_strategy": "inherited_grouped_split_roles_from_activation_rows_contract",
            "allowed_split_roles": sorted(ALLOWED_SPLIT_ROLES),
            "leakage_group_fields": REQUIRED_LEAKAGE_GROUP_FIELDS,
            "random_row_splits_allowed": False,
            "grouped_split_required_for_evidence_facing_comparisons": True,
        },
        "baseline_registry": [
            {"baseline_id": "majority_class", "status": "planned"},
            {"baseline_id": "scalar_threshold", "status": "planned"},
            {"baseline_id": "logistic_or_ridge", "status": "planned"},
            {"baseline_id": "nearest_centroid", "status": "planned"},
        ],
        "rows": rows,
        "limitations": ["fixture activation-backed aggregate row dataset; not benchmark evidence"],
    }


def test_activation_baseline_observer_report_is_metadata_only() -> None:
    report = build_activation_baseline_observer_report(sample_dataset())
    serialized = json.dumps(report, sort_keys=True)

    assert report["schema_version"] == "sno.signature_fidelity_activation_baseline_observer.v0"
    assert report["claim_classification"] == ACTIVATION_BASELINE_OBSERVER_CLAIM_CLASSIFICATION
    assert report["source_dataset_schema_version"] == ACTIVATION_ROWS_OUTPUT_SCHEMA_VERSION
    assert report["scope"]["mode"] == "declared_train_eval_split"
    assert report["scope"]["random_row_splits_used"] is False
    assert {baseline["baseline_id"] for baseline in report["baselines"]} == {
        "majority_class",
        "scalar_threshold",
        "linear_ridge_ovr",
        "nearest_centroid_activation",
        "abstention_policy",
    }
    assert {control["control_id"] for control in report["negative_controls"]} == {
        "shuffled_labels",
        "randomized_features",
        "feature_family_ablation",
        "split_role_permutation_rejection",
        "metadata_only_baseline_comparison",
    }
    assert "prompt_text" not in serialized
    assert "top_tokens" not in serialized
    assert ".safetensors" not in serialized
    assert ".jsonl" not in serialized
    assert validate_activation_baseline_observer_report(report)["valid"] is True


def test_activation_baseline_observer_reports_required_metrics() -> None:
    report = build_activation_baseline_observer_report(sample_dataset())
    baselines = {baseline["baseline_id"]: baseline for baseline in report["baselines"]}

    scalar = baselines["scalar_threshold"]["result"]
    ridge = baselines["linear_ridge_ovr"]["result"]
    centroid = baselines["nearest_centroid_activation"]["result"]
    abstention = baselines["abstention_policy"]["result"]

    assert scalar["accuracy"] is not None
    assert scalar["macro_f1"] is not None
    assert scalar["multiclass_brier_score"] is not None
    assert scalar["binary_metric_context_reduction"]["positive_label"] == "aggregate_summary_with_metric_context"
    assert ridge["feature_count"] > 0
    assert ridge["weights_rendered"] is False
    assert centroid["trained_label_count"] == 2
    assert abstention["abstained_count"] == 2
    assert abstention["coverage"] == 0.0


def test_activation_baseline_observer_negative_controls_are_declared() -> None:
    report = build_activation_baseline_observer_report(sample_dataset())
    controls = {control["control_id"]: control for control in report["negative_controls"]}

    assert controls["shuffled_labels"]["status"] == "run"
    assert controls["randomized_features"]["status"] == "run"
    assert controls["feature_family_ablation"]["status"] == "run"
    assert len(controls["feature_family_ablation"]["ablations"]) == len(REQUIRED_FEATURE_FAMILIES)
    assert controls["split_role_permutation_rejection"]["status"] == "rejected"
    assert controls["metadata_only_baseline_comparison"]["status"] == "deferred_to_A5"


def test_activation_baseline_observer_validator_rejects_leaky_split() -> None:
    report = build_activation_baseline_observer_report(sample_dataset(leaky_split=True))
    validation = validate_activation_baseline_observer_report(report)

    assert validation["valid"] is False
    assert "train_eval_leakage_group_overlap" in validation["errors"]


def test_activation_baseline_observer_validator_rejects_random_split_marker() -> None:
    report = build_activation_baseline_observer_report(sample_dataset())
    report["scope"]["random_row_splits_used"] = True

    validation = validate_activation_baseline_observer_report(report)

    assert validation["valid"] is False
    assert "random_row_splits_must_not_be_used" in validation["errors"]


def test_activation_baseline_observer_validator_rejects_raw_payload_markers() -> None:
    report = build_activation_baseline_observer_report(sample_dataset())
    report["hidden_states"] = [[1.0, 2.0]]

    validation = validate_activation_baseline_observer_report(report)

    assert validation["valid"] is False
    assert "prohibited_raw_payload_or_claim_marker_present" in validation["errors"]
    assert "hidden_states" in validation["prohibited_key_paths"]


def test_activation_baseline_observer_cli_writes_and_validates_outside_repo(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    dataset_path = tmp_path / "activation_rows.json"
    report_path = tmp_path / "activation_baseline_observer_report.json"
    dataset_path.write_text(json.dumps(sample_dataset(), indent=2, sort_keys=True) + "\n")

    main([
        "--repo-root",
        str(Path.cwd()),
        "--dataset",
        str(dataset_path),
        "--output",
        str(report_path),
    ])
    validate_main(["--report", str(report_path)])

    output = capsys.readouterr().out
    payload = json.loads(report_path.read_text())
    assert '"valid": true' in output
    assert payload["scope"]["mode"] == "declared_train_eval_split"
