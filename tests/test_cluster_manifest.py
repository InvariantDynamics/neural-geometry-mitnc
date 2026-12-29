from __future__ import annotations

import json
from pathlib import Path

import pytest

from neural_geometry.cluster_manifest import (
    DEFAULT_CLUSTERING_UNIT,
    main,
    stable_cluster_id,
    validate_cluster_manifest,
    validate_cluster_manifest_path,
    validate_statistical_metadata,
)

FIXTURE_ROOT = Path(__file__).parent / "fixtures" / "cluster_manifests"
SCHEMA_PATH = Path(__file__).parents[1] / "protocols" / "cluster_manifest_schema.json"


def test_schema_matches_supported_privacy_contract() -> None:
    schema = json.loads(SCHEMA_PATH.read_text())
    properties = schema["properties"]

    assert "prompts" not in properties
    assert "metadata" not in properties
    assert "statistical_metadata" in properties
    assert set(properties["artifacts"]["items"]["properties"]) == {"artifact_id", "artifact_kind", "path", "sha256", "shape"}


def test_valid_cluster_manifest_fixture_passes() -> None:
    report = validate_cluster_manifest_path(FIXTURE_ROOT / "valid_weekday_cluster_v0.json")

    assert report == {
        "path": str(FIXTURE_ROOT / "valid_weekday_cluster_v0.json"),
        "schema_version": "sno.cluster_manifest.v0",
        "cluster_id": "cluster_2beab08a370415c9",
        "split_role": "METRIC_TRAINING",
        "clustering_unit": DEFAULT_CLUSTERING_UNIT,
        "prompt_count": 2,
        "valid": True,
    }


def test_stable_cluster_id_uses_concept_template_seed_model_and_frame() -> None:
    manifest = {
        "concept_family": "weekday",
        "exemplar": "Monday",
        "template_id": "weekday_successor_template_v0",
        "seed": 42,
        "model_id": "openai-community/gpt2",
        "frame_id": "frame_gpt2_layer6_final_token_weekday",
    }

    assert stable_cluster_id(manifest) == "cluster_2beab08a370415c9"


def test_invalid_missing_frame_fails_predictably() -> None:
    with pytest.raises(ValueError, match=r"missing required fields: \['frame_id'\]"):
        validate_cluster_manifest_path(FIXTURE_ROOT / "invalid_missing_frame_v0.json")


def test_confirmatory_statistics_reject_prompt_level_clustering_fixture() -> None:
    with pytest.raises(ValueError, match="confirmatory inference may not use prompt-level clustering"):
        validate_cluster_manifest_path(FIXTURE_ROOT / "invalid_prompt_level_confirmatory_v0.json")


def test_cluster_manifest_rejects_prompt_text_persistence() -> None:
    manifest = {
        "schema_version": "sno.cluster_manifest.v0",
        "cluster_id": "cluster_2beab08a370415c9",
        "concept_family": "weekday",
        "exemplar": "Monday",
        "template_id": "weekday_successor_template_v0",
        "seed": 42,
        "split_role": "METRIC_TRAINING",
        "prompt_ids": ["prompt_weekday_monday_successor_001"],
        "model_id": "openai-community/gpt2",
        "frame_id": "frame_gpt2_layer6_final_token_weekday",
        "clustering_unit": DEFAULT_CLUSTERING_UNIT,
        "evidence_class": "EXPLORATORY",
        "prompt_text": "Monday comes before Tuesday",
    }

    with pytest.raises(ValueError, match="sensitive field is not allowed"):
        validate_cluster_manifest(manifest)


def test_cluster_manifest_rejects_nested_prompt_text_persistence() -> None:
    manifest = {
        "schema_version": "sno.cluster_manifest.v0",
        "cluster_id": "cluster_2beab08a370415c9",
        "concept_family": "weekday",
        "exemplar": "Monday",
        "template_id": "weekday_successor_template_v0",
        "seed": 42,
        "split_role": "METRIC_TRAINING",
        "prompt_ids": ["prompt_weekday_monday_successor_001"],
        "model_id": "openai-community/gpt2",
        "frame_id": "frame_gpt2_layer6_final_token_weekday",
        "clustering_unit": DEFAULT_CLUSTERING_UNIT,
        "evidence_class": "EXPLORATORY",
        "statistical_metadata": {
            "schema_version": "sno.statistical_metadata.v0",
            "test_type": "CLUSTER_PERMUTATION",
            "permutation_count": 100,
            "correction_method": "NONE",
            "alpha": 0.05,
            "effect_size_type": "spearman_rho",
            "clustering_unit": DEFAULT_CLUSTERING_UNIT,
            "confirmatory": False,
            "raw_prompt": "Monday comes before Tuesday",
        },
    }

    with pytest.raises(ValueError, match="sensitive field is not allowed"):
        validate_cluster_manifest(manifest)


def test_cluster_manifest_rejects_unknown_fields() -> None:
    manifest = {
        "schema_version": "sno.cluster_manifest.v0",
        "cluster_id": "cluster_2beab08a370415c9",
        "concept_family": "weekday",
        "exemplar": "Monday",
        "template_id": "weekday_successor_template_v0",
        "seed": 42,
        "split_role": "METRIC_TRAINING",
        "prompt_ids": ["prompt_weekday_monday_successor_001"],
        "model_id": "openai-community/gpt2",
        "frame_id": "frame_gpt2_layer6_final_token_weekday",
        "clustering_unit": DEFAULT_CLUSTERING_UNIT,
        "evidence_class": "EXPLORATORY",
        "metadata": {"description": "free-form fields are not supported"},
    }

    with pytest.raises(ValueError, match="unsupported fields"):
        validate_cluster_manifest(manifest)


def test_cluster_manifest_rejects_prompt_text_as_prompt_id() -> None:
    manifest = {
        "schema_version": "sno.cluster_manifest.v0",
        "cluster_id": "cluster_2beab08a370415c9",
        "concept_family": "weekday",
        "exemplar": "Monday",
        "template_id": "weekday_successor_template_v0",
        "seed": 42,
        "split_role": "METRIC_TRAINING",
        "prompt_ids": ["Monday comes before Tuesday"],
        "model_id": "openai-community/gpt2",
        "frame_id": "frame_gpt2_layer6_final_token_weekday",
        "clustering_unit": DEFAULT_CLUSTERING_UNIT,
        "evidence_class": "EXPLORATORY",
    }

    with pytest.raises(ValueError, match="prompt_id is not a safe identifier"):
        validate_cluster_manifest(manifest)


def test_cluster_manifest_rejects_raw_activation_artifact_kind() -> None:
    manifest = {
        "schema_version": "sno.cluster_manifest.v0",
        "cluster_id": "cluster_2beab08a370415c9",
        "concept_family": "weekday",
        "exemplar": "Monday",
        "template_id": "weekday_successor_template_v0",
        "seed": 42,
        "split_role": "METRIC_TRAINING",
        "prompt_ids": ["prompt_weekday_monday_successor_001"],
        "model_id": "openai-community/gpt2",
        "frame_id": "frame_gpt2_layer6_final_token_weekday",
        "clustering_unit": DEFAULT_CLUSTERING_UNIT,
        "evidence_class": "EXPLORATORY",
        "artifacts": [
            {
                "artifact_id": "artifact_raw_activations",
                "artifact_kind": "raw_activations",
                "path": "artifacts/activations/raw.npy",
                "sha256": "0" * 64,
            }
        ],
    }

    with pytest.raises(ValueError, match="unsupported artifact_kind"):
        validate_cluster_manifest(manifest)


def test_cluster_manifest_rejects_duplicate_prompt_ids() -> None:
    manifest = {
        "schema_version": "sno.cluster_manifest.v0",
        "cluster_id": "cluster_2beab08a370415c9",
        "concept_family": "weekday",
        "exemplar": "Monday",
        "template_id": "weekday_successor_template_v0",
        "seed": 42,
        "split_role": "METRIC_TRAINING",
        "prompt_ids": [
            "prompt_weekday_monday_successor_001",
            "prompt_weekday_monday_successor_001",
        ],
        "model_id": "openai-community/gpt2",
        "frame_id": "frame_gpt2_layer6_final_token_weekday",
        "clustering_unit": DEFAULT_CLUSTERING_UNIT,
        "evidence_class": "EXPLORATORY",
    }

    with pytest.raises(ValueError, match="prompt_ids must be unique"):
        validate_cluster_manifest(manifest)


def test_cluster_manifest_rejects_unstable_cluster_id() -> None:
    manifest = {
        "schema_version": "sno.cluster_manifest.v0",
        "cluster_id": "cluster_not_the_semantic_hash",
        "concept_family": "weekday",
        "exemplar": "Monday",
        "template_id": "weekday_successor_template_v0",
        "seed": 42,
        "split_role": "METRIC_TRAINING",
        "prompt_ids": ["prompt_weekday_monday_successor_001"],
        "model_id": "openai-community/gpt2",
        "frame_id": "frame_gpt2_layer6_final_token_weekday",
        "clustering_unit": DEFAULT_CLUSTERING_UNIT,
        "evidence_class": "EXPLORATORY",
    }

    with pytest.raises(ValueError, match="cluster_id is not stable"):
        validate_cluster_manifest(manifest)


def test_statistical_metadata_allows_prompt_level_only_for_nonconfirmatory_debug() -> None:
    validate_statistical_metadata(
        {
            "schema_version": "sno.statistical_metadata.v0",
            "test_type": "CLUSTER_PERMUTATION",
            "permutation_count": 100,
            "correction_method": "NONE",
            "alpha": 0.05,
            "effect_size_type": "spearman_rho",
            "clustering_unit": "prompt_id",
            "confirmatory": False,
        }
    )


def test_statistical_metadata_requires_enough_confirmatory_permutations() -> None:
    with pytest.raises(ValueError, match="at least 1000 permutations"):
        validate_statistical_metadata(
            {
                "schema_version": "sno.statistical_metadata.v0",
                "test_type": "CLUSTER_PERMUTATION",
                "permutation_count": 999,
                "correction_method": "NONE",
                "alpha": 0.05,
                "effect_size_type": "spearman_rho",
                "clustering_unit": DEFAULT_CLUSTERING_UNIT,
                "confirmatory": True,
            }
        )


def test_statistical_metadata_rejects_unknown_test_type() -> None:
    with pytest.raises(ValueError, match="unsupported test_type"):
        validate_statistical_metadata(
            {
                "schema_version": "sno.statistical_metadata.v0",
                "test_type": "UNREGISTERED_TEST",
                "permutation_count": 100,
                "correction_method": "NONE",
                "alpha": 0.05,
                "effect_size_type": "spearman_rho",
                "clustering_unit": DEFAULT_CLUSTERING_UNIT,
                "confirmatory": False,
            }
        )


def test_statistical_metadata_rejects_negative_permutation_count() -> None:
    with pytest.raises(ValueError, match="permutation_count must be non-negative"):
        validate_statistical_metadata(
            {
                "schema_version": "sno.statistical_metadata.v0",
                "test_type": "CLUSTER_PERMUTATION",
                "permutation_count": -1,
                "correction_method": "NONE",
                "alpha": 0.05,
                "effect_size_type": "spearman_rho",
                "clustering_unit": DEFAULT_CLUSTERING_UNIT,
                "confirmatory": False,
            }
        )


def test_cluster_manifest_cli_emits_validation_report(capsys: pytest.CaptureFixture[str]) -> None:
    main([str(FIXTURE_ROOT / "valid_weekday_cluster_v0.json")])

    assert '"schema_version": "sno.cluster_manifest_validation.v0"' in capsys.readouterr().out
