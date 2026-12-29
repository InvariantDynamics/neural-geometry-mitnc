from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest

from neural_geometry.benchmark_contracts import (
    REQUIRED_GATE_IDS,
    REQUIRED_SPLIT_ROLES,
    main,
    REQUIRED_RUN_ARTIFACT_KINDS,
    build_benchmark_run_manifest,
    build_emitted_manifest_set,
    build_emitted_manifests_main,
    build_run_manifest_main,
    validate_activation_manifest,
    validate_benchmark_contract_collection,
    validate_benchmark_contract_path,
    validate_benchmark_run_manifest,
    validate_benchmark_report_package,
    validate_behavior_manifest,
    validate_gate_report,
    validate_metric_bundle_manifest,
    validate_split_assignment_manifest,
)


FIXTURE_ROOT = Path(__file__).parents[1] / "protocols" / "benchmark_contracts"
PROTOCOL_ROOT = Path(__file__).parents[1] / "protocols"
MODEL_REGISTRY = PROTOCOL_ROOT / "models" / "small_causal_lms_v0.json"
SMOKE_SUITE_SPEC = PROTOCOL_ROOT / "smoke_suites" / "letters_multitemplate_pythia410m_v0.json"
SPLIT_FIXTURE = FIXTURE_ROOT / "cyclic_weekday_month_split_manifest_v0.json"
GATE_FIXTURE = FIXTURE_ROOT / "cyclic_weekday_month_gate_report_v0.json"
RUN_FIXTURE = FIXTURE_ROOT / "cyclic_weekday_month_run_manifest_v0.json"
ACTIVATION_FIXTURE = FIXTURE_ROOT / "cyclic_weekday_month_activation_manifest_v0.json"
BEHAVIOR_FIXTURE = FIXTURE_ROOT / "cyclic_weekday_month_behavior_manifest_v0.json"
METRIC_BUNDLE_FIXTURE = FIXTURE_ROOT / "cyclic_weekday_month_metric_bundle_manifest_v0.json"
BENCHMARK_REPORT_FIXTURE = FIXTURE_ROOT / "cyclic_weekday_month_benchmark_report_package_v0.json"


def load_fixture(path: Path) -> dict[str, object]:
    return json.loads(path.read_text())


def test_valid_split_assignment_manifest_fixture_passes() -> None:
    report = validate_benchmark_contract_path(SPLIT_FIXTURE)

    assert report["schema_version"] == "sno.benchmark_contract_validation.v0"
    assert report["contract_kind"] == "split_assignment_manifest"
    assert report["benchmark_id"] == "cyclic_weekday_month_local_benchmark_v0"
    assert set(report["split_roles"]) == REQUIRED_SPLIT_ROLES
    assert report["assignment_count"] == 4
    assert report["valid"] is True


def test_valid_gate_report_fixture_passes() -> None:
    report = validate_benchmark_contract_path(GATE_FIXTURE)

    assert report["schema_version"] == "sno.benchmark_contract_validation.v0"
    assert report["contract_kind"] == "gate_report"
    assert report["benchmark_id"] == "cyclic_weekday_month_local_benchmark_v0"
    assert set(report["gate_ids"]) == REQUIRED_GATE_IDS
    assert report["gate_count"] == 7
    assert report["overall_status"] == "NOT_RUN"
    assert report["valid"] is True


def test_valid_benchmark_run_manifest_fixture_passes() -> None:
    report = validate_benchmark_contract_path(RUN_FIXTURE)

    assert report["schema_version"] == "sno.benchmark_contract_validation.v0"
    assert report["contract_kind"] == "benchmark_run_manifest"
    assert report["benchmark_id"] == "cyclic_weekday_month_local_benchmark_v0"
    assert report["model_key"] == "pythia410m"
    assert report["layer_indices"] == [12, 24]
    assert set(report["artifact_kinds"]) == REQUIRED_RUN_ARTIFACT_KINDS
    assert report["valid"] is True


def test_valid_benchmark_run_manifest_with_base_dir_passes() -> None:
    manifest = load_fixture(RUN_FIXTURE)
    report = validate_benchmark_run_manifest(manifest, base_dir=RUN_FIXTURE.parent)  # type: ignore[arg-type]

    assert report["valid"] is True


def test_valid_activation_manifest_fixture_passes() -> None:
    report = validate_benchmark_contract_path(ACTIVATION_FIXTURE)

    assert report["schema_version"] == "sno.benchmark_contract_validation.v0"
    assert report["contract_kind"] == "activation_manifest"
    assert report["benchmark_id"] == "cyclic_weekday_month_local_benchmark_v0"
    assert report["run_manifest_id"] == "run_manifest_cyclic_weekday_month_contract_v0"
    assert report["model_key"] == "pythia410m"
    assert report["layer_indices"] == [12, 24]
    assert report["storage_class"] == "external_lab_reference"
    assert report["split_role"] == "PRIMARY_EVALUATION"
    assert report["cluster_unit"] == "concept_exemplar_template_seed_checkpoint"
    assert report["valid"] is True


def test_valid_behavior_manifest_fixture_passes() -> None:
    report = validate_benchmark_contract_path(BEHAVIOR_FIXTURE)

    assert report["schema_version"] == "sno.benchmark_contract_validation.v0"
    assert report["contract_kind"] == "behavior_manifest"
    assert report["benchmark_id"] == "cyclic_weekday_month_local_benchmark_v0"
    assert report["run_manifest_id"] == "run_manifest_cyclic_weekday_month_contract_v0"
    assert report["model_key"] == "pythia410m"
    assert report["layer_indices"] == [12, 24]
    assert report["storage_class"] == "external_lab_reference"
    assert report["split_role"] == "PRIMARY_EVALUATION"
    assert report["cluster_unit"] == "concept_exemplar_template_seed_checkpoint"
    assert report["valid"] is True


def test_valid_metric_bundle_manifest_fixture_passes() -> None:
    report = validate_benchmark_contract_path(METRIC_BUNDLE_FIXTURE)

    assert report["schema_version"] == "sno.benchmark_contract_validation.v0"
    assert report["contract_kind"] == "metric_bundle_manifest"
    assert report["benchmark_id"] == "cyclic_weekday_month_local_benchmark_v0"
    assert report["run_manifest_id"] == "run_manifest_cyclic_weekday_month_contract_v0"
    assert report["model_key"] == "pythia410m"
    assert report["layer_indices"] == [12, 24]
    assert report["split_role"] == "PRIMARY_EVALUATION"
    assert set(report["metric_families"]) == {
        "projection_shadow",
        "structural_observability",
        "local_geometry_distortion",
        "observer_metric_error",
    }
    assert report["cluster_unit"] == "concept_exemplar_template_seed_checkpoint"
    assert report["valid"] is True


def test_valid_benchmark_report_package_fixture_passes() -> None:
    report = validate_benchmark_contract_path(BENCHMARK_REPORT_FIXTURE)

    assert report["schema_version"] == "sno.benchmark_contract_validation.v0"
    assert report["contract_kind"] == "benchmark_report_package"
    assert report["benchmark_id"] == "cyclic_weekday_month_local_benchmark_v0"
    assert report["run_manifest_id"] == "run_manifest_cyclic_weekday_month_contract_v0"
    assert report["metric_bundle_manifest_id"] == "metric_bundle_manifest_cyclic_weekday_month_contract_v0"
    assert report["baseline_count"] == 3
    assert report["gate_count"] == 7
    assert report["failure_count"] == 3
    assert report["cluster_unit"] == "concept_exemplar_template_seed_checkpoint"
    assert report["valid"] is True


def test_benchmark_contract_collection_cross_checks_artifact_manifests() -> None:
    report = validate_benchmark_contract_collection(
        [
            SPLIT_FIXTURE,
            GATE_FIXTURE,
            RUN_FIXTURE,
            ACTIVATION_FIXTURE,
            BEHAVIOR_FIXTURE,
            METRIC_BUNDLE_FIXTURE,
            BENCHMARK_REPORT_FIXTURE,
        ]
    )

    assert report["valid"] is True
    assert len(report["contracts"]) == 7


def test_build_benchmark_run_manifest_matches_committed_fixture() -> None:
    generated = build_benchmark_run_manifest(
        model_registry_path=MODEL_REGISTRY,
        model_key="pythia410m",
        smoke_suite_spec_path=SMOKE_SUITE_SPEC,
        split_manifest_path=SPLIT_FIXTURE,
        gate_report_path=GATE_FIXTURE,
        activation_manifest_path=ACTIVATION_FIXTURE,
        behavior_manifest_path=BEHAVIOR_FIXTURE,
        metric_bundle_manifest_path=METRIC_BUNDLE_FIXTURE,
        output_path=RUN_FIXTURE,
    )

    assert generated == load_fixture(RUN_FIXTURE)


def test_build_benchmark_run_manifest_cli_round_trips(tmp_path) -> None:  # type: ignore[no-untyped-def]
    output = tmp_path / "nested" / "generated_run_manifest.json"

    build_run_manifest_main(
        [
            "--model-registry",
            str(MODEL_REGISTRY),
            "--model-key",
            "pythia410m",
            "--smoke-suite-spec",
            str(SMOKE_SUITE_SPEC),
            "--split-manifest",
            str(SPLIT_FIXTURE),
            "--gate-report",
            str(GATE_FIXTURE),
            "--activation-manifest",
            str(ACTIVATION_FIXTURE),
            "--behavior-manifest",
            str(BEHAVIOR_FIXTURE),
            "--metric-bundle-manifest",
            str(METRIC_BUNDLE_FIXTURE),
            "--output",
            str(output),
        ]
    )

    report = validate_benchmark_contract_path(output)
    assert report["valid"] is True
    assert report["model_key"] == "pythia410m"


def test_build_benchmark_run_manifest_cli_is_deterministic(tmp_path) -> None:  # type: ignore[no-untyped-def]
    output = tmp_path / "generated_run_manifest.json"
    args = [
        "--model-registry",
        str(MODEL_REGISTRY),
        "--model-key",
        "pythia410m",
        "--smoke-suite-spec",
        str(SMOKE_SUITE_SPEC),
        "--split-manifest",
        str(SPLIT_FIXTURE),
        "--gate-report",
        str(GATE_FIXTURE),
        "--activation-manifest",
        str(ACTIVATION_FIXTURE),
        "--behavior-manifest",
        str(BEHAVIOR_FIXTURE),
        "--metric-bundle-manifest",
        str(METRIC_BUNDLE_FIXTURE),
        "--output",
        str(output),
    ]

    build_run_manifest_main(args)
    first = output.read_text()
    build_run_manifest_main(args)

    assert output.read_text() == first


def test_build_emitted_manifest_set_writes_metadata_only_contracts(tmp_path) -> None:  # type: ignore[no-untyped-def]
    paths = build_emitted_manifest_set(
        run_manifest_path=RUN_FIXTURE,
        gate_report_path=GATE_FIXTURE,
        output_dir=tmp_path,
        cluster_manifest_hash="b7fc567e4f68ef53218483130ce4e4925467518da32cfcdb76c21db8a3d72886",
        split_role="PRIMARY_EVALUATION",
        activation_artifact_uri="lab://neural-geometry-lab/artifacts/test/activations.safetensors",
        activation_sha256="1" * 64,
        behavior_artifact_uri="lab://neural-geometry-lab/artifacts/test/behavior.jsonl",
        behavior_sha256="2" * 64,
        metric_bundle_artifact_uri="lab://neural-geometry-lab/artifacts/test/metric_bundle.json",
        metric_bundle_sha256="3" * 64,
    )

    activation = json.loads((tmp_path / "activation_manifest.json").read_text())
    behavior = json.loads((tmp_path / "behavior_manifest.json").read_text())
    metric_bundle = json.loads((tmp_path / "metric_bundle_manifest.json").read_text())
    report_package = json.loads((tmp_path / "benchmark_report_package.json").read_text())
    assert set(paths) == {
        "activation_manifest",
        "behavior_manifest",
        "metric_bundle_manifest",
        "benchmark_report_package",
    }
    assert activation["artifact_uri"].startswith("lab://")
    assert behavior["artifact_uri"].startswith("lab://")
    assert metric_bundle["activation_manifest_id"] == activation["manifest_id"]
    assert metric_bundle["behavior_manifest_id"] == behavior["manifest_id"]
    assert report_package["metric_bundle_manifest_id"] == metric_bundle["manifest_id"]


def test_build_emitted_manifests_cli_writes_valid_contracts(tmp_path, capsys) -> None:  # type: ignore[no-untyped-def]
    build_emitted_manifests_main(
        [
            "--run-manifest",
            str(RUN_FIXTURE),
            "--gate-report",
            str(GATE_FIXTURE),
            "--output-dir",
            str(tmp_path),
            "--cluster-manifest-hash",
            "b7fc567e4f68ef53218483130ce4e4925467518da32cfcdb76c21db8a3d72886",
            "--activation-artifact-uri",
            "lab://neural-geometry-lab/artifacts/test/activations.safetensors",
            "--activation-sha256",
            "1" * 64,
            "--behavior-artifact-uri",
            "lab://neural-geometry-lab/artifacts/test/behavior.jsonl",
            "--behavior-sha256",
            "2" * 64,
            "--metric-bundle-artifact-uri",
            "lab://neural-geometry-lab/artifacts/test/metric_bundle.json",
            "--metric-bundle-sha256",
            "3" * 64,
        ]
    )

    output = capsys.readouterr().out
    assert "activation_manifest.json" in output
    assert (tmp_path / "benchmark_report_package.json").exists()


def test_split_assignment_manifest_rejects_missing_required_role() -> None:
    manifest = load_fixture(SPLIT_FIXTURE)
    manifest["assignments"] = [
        assignment for assignment in manifest["assignments"] if assignment["split_role"] != "REPLICATION"  # type: ignore[index]
    ]

    with pytest.raises(ValueError, match="missing split roles"):
        validate_split_assignment_manifest(manifest)  # type: ignore[arg-type]


def test_split_assignment_manifest_rejects_unit_leakage_across_roles() -> None:
    manifest = load_fixture(SPLIT_FIXTURE)
    assignments = deepcopy(manifest["assignments"])
    assignments[1]["unit_ids"][0] = assignments[0]["unit_ids"][0]
    manifest["assignments"] = assignments

    with pytest.raises(ValueError, match="unit_id assigned to multiple split roles"):
        validate_split_assignment_manifest(manifest)  # type: ignore[arg-type]


def test_split_assignment_manifest_rejects_template_leakage_across_roles() -> None:
    manifest = load_fixture(SPLIT_FIXTURE)
    assignments = deepcopy(manifest["assignments"])
    assignments[1]["template_ids"][0] = assignments[0]["template_ids"][0]
    manifest["assignments"] = assignments

    with pytest.raises(ValueError, match="template_id leaks across split roles"):
        validate_split_assignment_manifest(manifest)  # type: ignore[arg-type]


def test_split_assignment_manifest_rejects_seed_leakage_across_roles() -> None:
    manifest = load_fixture(SPLIT_FIXTURE)
    assignments = deepcopy(manifest["assignments"])
    assignments[1]["seeds"][0] = assignments[0]["seeds"][0]
    manifest["assignments"] = assignments

    with pytest.raises(ValueError, match="seed leaks across split roles"):
        validate_split_assignment_manifest(manifest)  # type: ignore[arg-type]


def test_split_assignment_manifest_rejects_prompt_text_payloads() -> None:
    manifest = load_fixture(SPLIT_FIXTURE)
    manifest["assignments"][0]["prompt_text"] = "Monday follows Sunday"  # type: ignore[index]

    with pytest.raises(ValueError, match="sensitive field"):
        validate_split_assignment_manifest(manifest)  # type: ignore[arg-type]


def test_gate_report_rejects_missing_required_gate() -> None:
    report = load_fixture(GATE_FIXTURE)
    report["gate_results"] = [
        gate for gate in report["gate_results"] if gate["gate_id"] != "G7_CLAIM_BOUNDARY"  # type: ignore[index]
    ]

    with pytest.raises(ValueError, match="missing required gates"):
        validate_gate_report(report)  # type: ignore[arg-type]


def test_gate_report_rejects_missing_gate_fields() -> None:
    report = load_fixture(GATE_FIXTURE)
    del report["gate_results"][0]["threshold"]  # type: ignore[index]

    with pytest.raises(ValueError, match="gate result is missing required fields"):
        validate_gate_report(report)  # type: ignore[arg-type]


def test_gate_report_rejects_nonblocking_required_gate() -> None:
    report = load_fixture(GATE_FIXTURE)
    report["gate_results"][0]["blocks_claims"] = False  # type: ignore[index]

    with pytest.raises(ValueError, match="required gate must block claims"):
        validate_gate_report(report)  # type: ignore[arg-type]


def test_benchmark_run_manifest_rejects_missing_artifact_kind() -> None:
    manifest = load_fixture(RUN_FIXTURE)
    manifest["artifact_refs"] = [
        artifact_ref for artifact_ref in manifest["artifact_refs"] if artifact_ref["artifact_kind"] != "gate_report"  # type: ignore[index]
    ]

    with pytest.raises(ValueError, match="missing artifact kinds"):
        validate_benchmark_run_manifest(manifest)  # type: ignore[arg-type]


def test_benchmark_run_manifest_rejects_duplicate_artifact_kind() -> None:
    manifest = load_fixture(RUN_FIXTURE)
    artifact_refs = deepcopy(manifest["artifact_refs"])
    artifact_refs[1]["artifact_kind"] = artifact_refs[0]["artifact_kind"]
    manifest["artifact_refs"] = artifact_refs

    with pytest.raises(ValueError, match="duplicate artifact_kind"):
        validate_benchmark_run_manifest(manifest)  # type: ignore[arg-type]


def test_benchmark_run_manifest_rejects_unsorted_layer_policy() -> None:
    manifest = load_fixture(RUN_FIXTURE)
    manifest["frame_policy"]["layer_indices"] = [24, 12]  # type: ignore[index]

    with pytest.raises(ValueError, match="layer_indices must be sorted"):
        validate_benchmark_run_manifest(manifest)  # type: ignore[arg-type]


def test_benchmark_run_manifest_rejects_sensitive_payloads() -> None:
    manifest = load_fixture(RUN_FIXTURE)
    manifest["artifact_refs"][0]["model_outputs"] = ["not allowed"]  # type: ignore[index]

    with pytest.raises(ValueError, match="sensitive field"):
        validate_benchmark_run_manifest(manifest)  # type: ignore[arg-type]


def test_benchmark_contract_cli_emits_collection_report(capsys) -> None:  # type: ignore[no-untyped-def]
    main(
        [
            str(SPLIT_FIXTURE),
            str(GATE_FIXTURE),
            str(RUN_FIXTURE),
            str(ACTIVATION_FIXTURE),
            str(BEHAVIOR_FIXTURE),
            str(METRIC_BUNDLE_FIXTURE),
            str(BENCHMARK_REPORT_FIXTURE),
        ]
    )

    output = capsys.readouterr().out
    assert '"schema_version": "sno.benchmark_contract_collection_validation.v0"' in output
    assert '"contract_kind": "split_assignment_manifest"' in output
    assert '"contract_kind": "gate_report"' in output
    assert '"contract_kind": "benchmark_run_manifest"' in output
    assert '"contract_kind": "activation_manifest"' in output
    assert '"contract_kind": "behavior_manifest"' in output
    assert '"contract_kind": "metric_bundle_manifest"' in output
    assert '"contract_kind": "benchmark_report_package"' in output


def test_benchmark_run_manifest_rejects_missing_sha256() -> None:
    manifest = load_fixture(RUN_FIXTURE)
    artifact_refs = deepcopy(manifest["artifact_refs"])
    del artifact_refs[0]["sha256"]  # type: ignore[index]
    manifest["artifact_refs"] = artifact_refs

    with pytest.raises(ValueError, match="missing required fields"):
        validate_benchmark_run_manifest(manifest)  # type: ignore[arg-type]


def test_benchmark_run_manifest_rejects_sha256_mismatch() -> None:
    manifest = load_fixture(RUN_FIXTURE)
    artifact_refs = deepcopy(manifest["artifact_refs"])
    artifact_refs[0]["sha256"] = "a" * 64  # type: ignore[index]
    manifest["artifact_refs"] = artifact_refs

    with pytest.raises(ValueError, match="sha256 mismatch"):
        validate_benchmark_run_manifest(manifest, base_dir=RUN_FIXTURE.parent)  # type: ignore[arg-type]


def test_benchmark_run_manifest_rejects_missing_artifact_file() -> None:
    manifest = load_fixture(RUN_FIXTURE)
    artifact_refs = deepcopy(manifest["artifact_refs"])
    artifact_refs[0]["path"] = "nonexistent_file.json"  # type: ignore[index]
    manifest["artifact_refs"] = artifact_refs

    with pytest.raises(ValueError, match="artifact_ref path does not exist"):
        validate_benchmark_run_manifest(manifest, base_dir=RUN_FIXTURE.parent)  # type: ignore[arg-type]


def test_benchmark_run_manifest_rejects_split_manifest_id_mismatch() -> None:
    manifest = load_fixture(RUN_FIXTURE)
    manifest["split_manifest_id"] = "wrong_split_id"  # type: ignore[index]

    with pytest.raises(ValueError, match="split_assignment_manifest artifact_id .* does not match split_manifest_id"):
        validate_benchmark_run_manifest(manifest, base_dir=RUN_FIXTURE.parent)  # type: ignore[arg-type]


def test_benchmark_run_manifest_rejects_gate_report_id_mismatch() -> None:
    manifest = load_fixture(RUN_FIXTURE)
    manifest["gate_report_id"] = "wrong_gate_id"  # type: ignore[index]

    with pytest.raises(ValueError, match="gate_report artifact_id .* does not match gate_report_id"):
        validate_benchmark_run_manifest(manifest, base_dir=RUN_FIXTURE.parent)  # type: ignore[arg-type]


def test_activation_manifest_rejects_raw_payload_fields() -> None:
    manifest = load_fixture(ACTIVATION_FIXTURE)
    manifest["hidden_states"] = [[0.0]]

    with pytest.raises(ValueError, match="sensitive field"):
        validate_activation_manifest(manifest)  # type: ignore[arg-type]


def test_behavior_manifest_rejects_logits_payload_fields() -> None:
    manifest = load_fixture(BEHAVIOR_FIXTURE)
    manifest["logits"] = [0.1, 0.2]

    with pytest.raises(ValueError, match="sensitive field"):
        validate_behavior_manifest(manifest)  # type: ignore[arg-type]


def test_activation_manifest_rejects_non_lab_uri() -> None:
    manifest = load_fixture(ACTIVATION_FIXTURE)
    manifest["artifact_uri"] = "file:///Users/example/neural-geometry-lab/artifacts/local.safetensors"

    with pytest.raises(ValueError, match="lab:// URI"):
        validate_activation_manifest(manifest)  # type: ignore[arg-type]


def test_behavior_manifest_rejects_invalid_storage_class() -> None:
    manifest = load_fixture(BEHAVIOR_FIXTURE)
    manifest["storage_class"] = "repo_tracked_payload"

    with pytest.raises(ValueError, match="unsupported storage_class"):
        validate_behavior_manifest(manifest)  # type: ignore[arg-type]


def test_activation_manifest_rejects_bad_split_role() -> None:
    manifest = load_fixture(ACTIVATION_FIXTURE)
    manifest["split_role"] = "PROMPT_LEVEL_EVALUATION"

    with pytest.raises(ValueError, match="unsupported split_role"):
        validate_activation_manifest(manifest)  # type: ignore[arg-type]


def test_behavior_manifest_rejects_missing_statistical_metadata() -> None:
    manifest = load_fixture(BEHAVIOR_FIXTURE)
    del manifest["statistical_metadata"]

    with pytest.raises(ValueError, match="missing required fields"):
        validate_behavior_manifest(manifest)  # type: ignore[arg-type]


def test_activation_manifest_rejects_prompt_level_cluster_unit() -> None:
    manifest = load_fixture(ACTIVATION_FIXTURE)
    manifest["statistical_metadata"]["cluster_unit"] = "prompt"  # type: ignore[index]

    with pytest.raises(ValueError, match="prompt-level resampling is prohibited"):
        validate_activation_manifest(manifest)  # type: ignore[arg-type]


def test_behavior_manifest_rejects_invalid_statistical_correction() -> None:
    manifest = load_fixture(BEHAVIOR_FIXTURE)
    manifest["statistical_metadata"]["correction"] = "uncorrected_primary_claim"  # type: ignore[index]

    with pytest.raises(ValueError, match="unsupported statistical correction"):
        validate_behavior_manifest(manifest)  # type: ignore[arg-type]


def test_behavior_manifest_rejects_invalid_alpha() -> None:
    manifest = load_fixture(BEHAVIOR_FIXTURE)
    manifest["statistical_metadata"]["alpha"] = 1.5  # type: ignore[index]

    with pytest.raises(ValueError, match="alpha must be numeric"):
        validate_behavior_manifest(manifest)  # type: ignore[arg-type]


def test_metric_bundle_manifest_rejects_missing_metric_family() -> None:
    manifest = load_fixture(METRIC_BUNDLE_FIXTURE)
    manifest["metric_families"] = ["projection_shadow", "structural_observability", "local_geometry_distortion"]

    with pytest.raises(ValueError, match="missing metric families"):
        validate_metric_bundle_manifest(manifest)  # type: ignore[arg-type]


def test_metric_bundle_manifest_rejects_unknown_metric_family() -> None:
    manifest = load_fixture(METRIC_BUNDLE_FIXTURE)
    manifest["metric_families"].append("unsupported_metric")  # type: ignore[union-attr]

    with pytest.raises(ValueError, match="unsupported metric families"):
        validate_metric_bundle_manifest(manifest)  # type: ignore[arg-type]


def test_metric_bundle_manifest_rejects_payload_fields() -> None:
    manifest = load_fixture(METRIC_BUNDLE_FIXTURE)
    manifest["logits"] = [0.1, 0.2]

    with pytest.raises(ValueError, match="sensitive field"):
        validate_metric_bundle_manifest(manifest)  # type: ignore[arg-type]


def test_benchmark_report_package_rejects_missing_required_gate() -> None:
    report = load_fixture(BENCHMARK_REPORT_FIXTURE)
    report["gate_results"] = [
        gate for gate in report["gate_results"] if gate["gate_id"] != "G7_CLAIM_BOUNDARY"  # type: ignore[index]
    ]

    with pytest.raises(ValueError, match="missing required gates"):
        validate_benchmark_report_package(report)  # type: ignore[arg-type]


def test_benchmark_report_package_rejects_missing_metric_bundle_ref() -> None:
    report = load_fixture(BENCHMARK_REPORT_FIXTURE)
    report["metric_bundle_refs"] = ["wrong_metric_bundle"]

    with pytest.raises(ValueError, match="metric_bundle_refs must include"):
        validate_benchmark_report_package(report)  # type: ignore[arg-type]


def test_benchmark_report_package_rejects_prompt_level_statistics() -> None:
    report = load_fixture(BENCHMARK_REPORT_FIXTURE)
    report["statistics"]["cluster_unit"] = "prompt"  # type: ignore[index]

    with pytest.raises(ValueError, match="prompt-level resampling is prohibited"):
        validate_benchmark_report_package(report)  # type: ignore[arg-type]


def test_benchmark_report_package_rejects_overlapping_controls() -> None:
    report = load_fixture(BENCHMARK_REPORT_FIXTURE)
    report["controls"]["negative_controls"].append("weekdays_cyclic_order")  # type: ignore[index]

    with pytest.raises(ValueError, match="must be disjoint"):
        validate_benchmark_report_package(report)  # type: ignore[arg-type]


def test_benchmark_report_package_rejects_payload_fields() -> None:
    report = load_fixture(BENCHMARK_REPORT_FIXTURE)
    report["model_outputs"] = ["not allowed"]

    with pytest.raises(ValueError, match="sensitive field"):
        validate_benchmark_report_package(report)  # type: ignore[arg-type]


def test_benchmark_contract_collection_rejects_missing_run_manifest(tmp_path) -> None:  # type: ignore[no-untyped-def]
    activation_path = tmp_path / "activation_manifest.json"
    activation_path.write_text(ACTIVATION_FIXTURE.read_text())

    with pytest.raises(ValueError, match="references missing run_manifest_id"):
        validate_benchmark_contract_collection([activation_path])


def test_benchmark_contract_collection_rejects_model_ref_mismatch(tmp_path) -> None:  # type: ignore[no-untyped-def]
    activation = load_fixture(ACTIVATION_FIXTURE)
    activation["model_ref"]["model_revision"] = "wrong_revision"  # type: ignore[index]
    activation_path = tmp_path / "activation_manifest.json"
    activation_path.write_text(json.dumps(activation, indent=2) + "\n")

    with pytest.raises(ValueError, match="model_ref does not match"):
        validate_benchmark_contract_collection([RUN_FIXTURE, activation_path])


def test_benchmark_contract_collection_rejects_frame_policy_mismatch(tmp_path) -> None:  # type: ignore[no-untyped-def]
    behavior = load_fixture(BEHAVIOR_FIXTURE)
    behavior["frame_policy"]["layer_indices"] = [12]  # type: ignore[index]
    behavior_path = tmp_path / "behavior_manifest.json"
    behavior_path.write_text(json.dumps(behavior, indent=2) + "\n")

    with pytest.raises(ValueError, match="frame_policy does not match"):
        validate_benchmark_contract_collection([RUN_FIXTURE, behavior_path])


def test_benchmark_contract_collection_rejects_metric_bundle_missing_activation_reference(tmp_path) -> None:  # type: ignore[no-untyped-def]
    metric_bundle = load_fixture(METRIC_BUNDLE_FIXTURE)
    metric_bundle["activation_manifest_id"] = "missing_activation_manifest"
    metric_bundle_path = tmp_path / "metric_bundle_manifest.json"
    metric_bundle_path.write_text(json.dumps(metric_bundle, indent=2) + "\n")

    with pytest.raises(ValueError, match="missing activation_manifest_id"):
        validate_benchmark_contract_collection([RUN_FIXTURE, ACTIVATION_FIXTURE, BEHAVIOR_FIXTURE, metric_bundle_path])


def test_benchmark_contract_collection_rejects_report_missing_metric_bundle(tmp_path) -> None:  # type: ignore[no-untyped-def]
    report_package = load_fixture(BENCHMARK_REPORT_FIXTURE)
    report_package["metric_bundle_manifest_id"] = "missing_metric_bundle"
    report_package["metric_bundle_refs"] = ["missing_metric_bundle"]
    report_path = tmp_path / "benchmark_report_package.json"
    report_path.write_text(json.dumps(report_package, indent=2) + "\n")

    with pytest.raises(ValueError, match="missing metric_bundle_manifest_id"):
        validate_benchmark_contract_collection([RUN_FIXTURE, GATE_FIXTURE, report_path])


def test_benchmark_contract_collection_rejects_report_gate_mismatch(tmp_path) -> None:  # type: ignore[no-untyped-def]
    report_package = load_fixture(BENCHMARK_REPORT_FIXTURE)
    report_package["gate_report_id"] = "wrong_gate_report"
    report_path = tmp_path / "benchmark_report_package.json"
    report_path.write_text(json.dumps(report_package, indent=2) + "\n")

    with pytest.raises(ValueError, match="gate_report_id does not match"):
        validate_benchmark_contract_collection(
            [RUN_FIXTURE, GATE_FIXTURE, ACTIVATION_FIXTURE, BEHAVIOR_FIXTURE, METRIC_BUNDLE_FIXTURE, report_path]
        )
