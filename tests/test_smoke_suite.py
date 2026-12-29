from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

from neural_geometry.smoke_suite import best_metric, build_suite_summary, summarize_expected_split
from neural_geometry.smoke_suite import summarize_expected_split_with_layer_policy
from neural_geometry.smoke_suite import (
    build_letters_multitemplate_smoke_suite_spec,
    build_smoke_suite_report_package,
    build_suite_spec_main,
    build_suite_summary_from_spec,
    load_suite_spec,
    render_smoke_suite_report_markdown,
    report_package_main,
    validate_suite_spec,
    validate_suite_spec_main,
    validate_report_package_main,
    validate_smoke_suite_report_package,
    write_smoke_suite_report_package,
)


def write_report(
    path: Path,
    *,
    run_id: str,
    prompt_set_id: str,
    model_id: str,
    passed: bool,
    layer_indices: list[int] | None = None,
) -> None:
    selected_layer_indices = layer_indices or [0]
    payload = {
        "schema_version": "sno.structure_recovery_report.v0",
        "run_id": run_id,
        "created_at": "2026-05-15T00:00:00Z",
        "evidence_class": "EXPLORATORY_STRUCTURE_RECOVERY_SMOKE",
        "model_id": model_id,
        "model_revision": "fixture-revision",
        "prompt_set_id": prompt_set_id,
        "prompt_set_sha256": f"sha-{prompt_set_id}",
        "prompt_ids": ["prompt_a", "prompt_b", "prompt_c"],
        "distance_unit_ids": ["unit_a", "unit_b", "unit_c"],
        "prompt_text_persisted": False,
        "concept_family": "synthetic_line",
        "ground_truth_topology": "I" if passed else "I_SHUFFLED_CONTROL",
        "structure": {"type": "line", "line_size": 3, "index_field": "line_index"},
        "aggregation": None,
        "structure_indices": [0, 1, 2],
        "cycle_indices": None,
        "labels": ["A", "B", "C"],
        "exploratory_gate": {
            "name": "EXPLORATORY_STRUCTURE_RECOVERY_SMOKE",
            "passed": passed,
            "criterion": "fixture",
            "percentile_gate": 0.95,
        },
        "layers": [
            {
                "layer_index": layer_index,
                "state_shape": [3, 2],
                "metrics": {
                    "cosine_distance": {
                        "observed_spearman": 0.1,
                        "permutation_percentile": 0.9,
                        "p_upper": 0.1,
                        "passed_exploratory_gate": False,
                    },
                    "euclidean_distance": {
                        "observed_spearman": 0.4 if passed else 0.01,
                        "permutation_percentile": 0.99 if passed else 0.51,
                        "p_upper": 0.01 if passed else 0.49,
                        "passed_exploratory_gate": passed,
                    },
                },
            }
            for layer_index in selected_layer_indices
        ],
        "limitations": ["fixture only"],
    }
    path.write_text(json.dumps(payload))


def write_run(
    run_root: Path,
    *,
    run_id: str,
    created_at: str,
    model_key: str,
    model_id: str,
    prompt_set_id: str,
    passed: bool,
    layer_indices: list[int] | None = None,
) -> Path:
    selected_layer_indices = layer_indices or [0]
    run_dir = run_root / run_id
    run_dir.mkdir(parents=True)
    report_path = run_dir / "structure_recovery_report.json"
    write_report(
        report_path,
        run_id=run_id,
        prompt_set_id=prompt_set_id,
        model_id=model_id,
        passed=passed,
        layer_indices=selected_layer_indices,
    )
    manifest = {
        "schema_version": "sno.smoke_run_manifest.v0",
        "run_id": run_id,
        "created_at": created_at,
        "model_key": model_key,
        "model_id": model_id,
        "model_revision": "fixture-revision",
        "prompt_set_id": prompt_set_id,
        "layer_indices": selected_layer_indices,
        "artifact_paths": {"structure_recovery_report": str(report_path)},
    }
    (run_dir / "manifest.json").write_text(json.dumps(manifest))
    return report_path


def write_suite_spec(path: Path) -> None:
    spec = {
        "schema_version": "sno.smoke_suite_spec.v0",
        "suite_id": "fixture_suite",
        "evidence_class": "EXPLORATORY_SMOKE_SUITE_SPEC",
        "report_kind": "structure_recovery_report",
        "expected": "positive_passes_control_fails",
        "pairs": [
            {
                "pair_id": "synthetic_pair",
                "model_key": "synthetic_key",
                "model_id": "synthetic",
                "expected_layer_indices": [0],
                "positive_prompt_set_id": "letters_multitemplate_v0",
                "control_prompt_set_id": "letters_multitemplate_shuffled_labels_v0",
            }
        ],
    }
    path.write_text(json.dumps(spec))


def build_fixture_suite_summary(tmp_path: Path) -> dict[str, object]:
    positive = tmp_path / "positive.json"
    control = tmp_path / "control.json"
    write_report(positive, run_id="run_positive", prompt_set_id="letters_multitemplate_v0", model_id="synthetic", passed=True)
    write_report(
        control,
        run_id="run_control",
        prompt_set_id="letters_multitemplate_shuffled_labels_v0",
        model_id="synthetic",
        passed=False,
    )
    pair_summary = summarize_expected_split_with_layer_policy(positive, control, [0])
    pair_summary["pair_id"] = "synthetic_pair"
    pair_summary["model_key"] = "synthetic_key"
    summary = {
        "schema_version": "sno.smoke_suite_summary.v0",
        "suite_id": "fixture_suite",
        "created_at": "2026-05-15T00:00:00Z",
        "evidence_class": "EXPLORATORY_SMOKE_SUITE_SUMMARY",
        "pair_count": 1,
        "passed": pair_summary["passed"],
        "pairs": [pair_summary],
        "limitations": [
            "suite summary only; not a validated benchmark",
            "requires precomputed structure recovery reports",
            "enforces smoke-suite expected layer policy without recomputing model activations",
            "does not persist raw activations or prompt text",
            "does not validate Projection Shadow, topology recovery, steering, H1, or H2 claims",
        ],
    }
    return summary


def test_best_metric_prefers_passing_high_percentile_candidate() -> None:
    report = {
        "run_id": "run_fixture",
        "layers": [
            {
                "layer_index": 1,
                "metrics": {
                    "cosine_distance": {
                        "observed_spearman": 0.2,
                        "permutation_percentile": 0.98,
                        "p_upper": 0.02,
                        "passed_exploratory_gate": True,
                    },
                    "euclidean_distance": {
                        "observed_spearman": 0.7,
                        "permutation_percentile": 0.99,
                        "p_upper": 0.01,
                        "passed_exploratory_gate": False,
                    },
                },
            }
        ],
    }

    assert best_metric(report) == {
        "layer_index": 1,
        "metric": "cosine_distance",
        "observed_spearman": 0.2,
        "permutation_percentile": 0.98,
        "p_upper": 0.02,
        "passed_exploratory_gate": True,
    }


def test_best_metric_ignores_degenerate_percentile_when_no_metric_passes() -> None:
    report = {
        "run_id": "run_fixture",
        "layers": [
            {
                "layer_index": 0,
                "metrics": {
                    "cosine_distance": {
                        "observed_spearman": 0.0,
                        "permutation_percentile": 1.0,
                        "p_upper": 1.0,
                        "passed_exploratory_gate": False,
                    },
                    "euclidean_distance": {
                        "observed_spearman": 0.12,
                        "permutation_percentile": 0.72,
                        "p_upper": 0.28,
                        "passed_exploratory_gate": False,
                    },
                },
            }
        ],
    }

    assert best_metric(report) == {
        "layer_index": 0,
        "metric": "euclidean_distance",
        "observed_spearman": 0.12,
        "permutation_percentile": 0.72,
        "p_upper": 0.28,
        "passed_exploratory_gate": False,
    }


def test_expected_split_passes_for_matching_positive_and_failing_control(tmp_path: Path) -> None:
    positive = tmp_path / "positive.json"
    control = tmp_path / "control.json"
    write_report(positive, run_id="run_positive", prompt_set_id="letters_multitemplate_v0", model_id="synthetic", passed=True)
    write_report(
        control,
        run_id="run_control",
        prompt_set_id="letters_multitemplate_shuffled_labels_v0",
        model_id="synthetic",
        passed=False,
    )

    summary = summarize_expected_split(positive, control)

    assert summary["passed"] is True
    assert summary["same_model"] is True
    assert summary["positive"]["exploratory_gate_passed"] is True
    assert summary["control"]["exploratory_gate_passed"] is False
    assert "prompt_texts" not in summary["positive"]


def test_expected_split_with_layer_policy_rejects_wrong_report_layers(tmp_path: Path) -> None:
    positive = tmp_path / "positive.json"
    control = tmp_path / "control.json"
    write_report(
        positive,
        run_id="run_positive",
        prompt_set_id="letters_multitemplate_v0",
        model_id="synthetic",
        passed=True,
        layer_indices=[0, 6, 12],
    )
    write_report(
        control,
        run_id="run_control",
        prompt_set_id="letters_multitemplate_shuffled_labels_v0",
        model_id="synthetic",
        passed=False,
        layer_indices=[6, 12],
    )

    try:
        summarize_expected_split_with_layer_policy(positive, control, [6, 12])
    except ValueError as error:
        assert "positive report layer_indices" in str(error)
    else:
        raise AssertionError("expected layer-policy mismatch to fail")


def test_suite_summary_fails_when_control_passes(tmp_path: Path) -> None:
    positive = tmp_path / "positive.json"
    control = tmp_path / "control.json"
    write_report(positive, run_id="run_positive", prompt_set_id="letters_multitemplate_v0", model_id="synthetic", passed=True)
    write_report(
        control,
        run_id="run_control",
        prompt_set_id="letters_multitemplate_shuffled_labels_v0",
        model_id="synthetic",
        passed=True,
    )

    summary = build_suite_summary([(positive, control)], suite_id="fixture_suite", created_at="2026-05-15T00:00:00Z")

    assert summary["suite_id"] == "fixture_suite"
    assert summary["passed"] is False
    assert summary["pairs"][0]["passed"] is False


def test_load_suite_spec_rejects_missing_pair_fields(tmp_path: Path) -> None:
    spec_path = tmp_path / "bad_suite.json"
    spec_path.write_text(
        json.dumps(
            {
                "schema_version": "sno.smoke_suite_spec.v0",
                "suite_id": "bad_suite",
                "evidence_class": "EXPLORATORY_SMOKE_SUITE_SPEC",
                "report_kind": "structure_recovery_report",
                "expected": "positive_passes_control_fails",
                "pairs": [{"pair_id": "missing_fields"}],
            }
        )
    )

    try:
        load_suite_spec(spec_path)
    except ValueError as exc:
        assert "missing fields" in str(exc)
    else:
        raise AssertionError("expected invalid suite spec to fail")


def test_validate_suite_spec_accepts_versioned_contract(tmp_path: Path) -> None:
    spec_path = tmp_path / "suite.json"
    write_suite_spec(spec_path)

    report = validate_suite_spec(spec_path)
    assert report["schema_version"] == "sno.smoke_suite_spec_validation.v0"
    assert report["suite_id"] == "fixture_suite"
    assert report["pair_count"] == 1
    assert report["valid"] is True


def test_load_suite_spec_rejects_invalid_expected_layer_indices(tmp_path: Path) -> None:
    spec_path = tmp_path / "bad_suite.json"
    write_suite_spec(spec_path)
    spec = json.loads(spec_path.read_text())
    spec["pairs"][0]["expected_layer_indices"] = [6, 0]
    spec_path.write_text(json.dumps(spec))

    try:
        load_suite_spec(spec_path)
    except ValueError as error:
        assert "expected_layer_indices must be sorted" in str(error)
    else:
        raise AssertionError("expected invalid expected_layer_indices to fail validation")


def test_validate_pythia_suite_spec_fixture_passes() -> None:
    spec_path = Path(__file__).parents[1] / "protocols" / "smoke_suites" / "letters_multitemplate_pythia70m_v0.json"

    report = validate_suite_spec(spec_path)

    assert report["suite_id"] == "letters_multitemplate_pythia70m_v0_local"
    assert report["pair_count"] == 1
    assert report["valid"] is True


def test_validate_pythia160m_suite_spec_fixture_passes() -> None:
    spec_path = Path(__file__).parents[1] / "protocols" / "smoke_suites" / "letters_multitemplate_pythia160m_v0.json"

    report = validate_suite_spec(spec_path)

    assert report["suite_id"] == "letters_multitemplate_pythia160m_v0_local"
    assert report["pair_count"] == 1
    assert report["valid"] is True


def test_validate_pythia410m_suite_spec_fixture_passes() -> None:
    spec_path = Path(__file__).parents[1] / "protocols" / "smoke_suites" / "letters_multitemplate_pythia410m_v0.json"

    report = validate_suite_spec(spec_path)

    assert report["suite_id"] == "letters_multitemplate_pythia410m_v0_local"
    assert report["pair_count"] == 1
    assert report["valid"] is True


def test_build_letters_multitemplate_smoke_suite_spec_uses_registry_layers() -> None:
    spec = build_letters_multitemplate_smoke_suite_spec(repo_root=Path.cwd(), model_key="pythia1b")

    assert spec["suite_id"] == "letters_multitemplate_pythia1b_v0_local"
    assert spec["pairs"][0]["model_key"] == "pythia1b"
    assert spec["pairs"][0]["model_id"] == "EleutherAI/pythia-1b-deduped"
    assert spec["pairs"][0]["expected_layer_indices"] == [8, 16]
    assert "prompt_text" not in json.dumps(spec)


def test_build_letters_multitemplate_smoke_suite_spec_rejects_llama_plan_only() -> None:
    try:
        build_letters_multitemplate_smoke_suite_spec(repo_root=Path.cwd(), model_key="llama4_scout_17b_16e_instruct")
    except ValueError as error:
        assert "not compatible" in str(error)
    else:
        raise AssertionError("expected plan-only Llama entry to be rejected")


def test_build_suite_spec_cli_writes_valid_spec(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    output = tmp_path / "letters_multitemplate_pythia1b_v0.json"

    build_suite_spec_main(["--repo-root", str(Path.cwd()), "--model-key", "pythia1b", "--output", str(output)])

    payload = json.loads(output.read_text())
    assert payload["pairs"][0]["expected_layer_indices"] == [8, 16]
    assert '"valid": true' in capsys.readouterr().out


def test_load_suite_spec_rejects_prompt_text_payloads(tmp_path: Path) -> None:
    spec_path = tmp_path / "bad_suite.json"
    write_suite_spec(spec_path)
    spec = json.loads(spec_path.read_text())
    spec["pairs"][0]["prompt_texts"] = ["A private prompt"]
    spec_path.write_text(json.dumps(spec))

    try:
        load_suite_spec(spec_path)
    except ValueError as error:
        assert "must not embed prompt text" in str(error)
    else:
        raise AssertionError("expected prompt text payload to fail validation")


def test_load_suite_spec_rejects_self_control_pairs(tmp_path: Path) -> None:
    spec_path = tmp_path / "bad_suite.json"
    write_suite_spec(spec_path)
    spec = json.loads(spec_path.read_text())
    spec["pairs"][0]["control_prompt_set_id"] = spec["pairs"][0]["positive_prompt_set_id"]
    spec_path.write_text(json.dumps(spec))

    try:
        load_suite_spec(spec_path)
    except ValueError as error:
        assert "distinct positive and control prompt sets" in str(error)
    else:
        raise AssertionError("expected self-control pair to fail validation")


def test_validate_suite_spec_cli_emits_validation_report(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    spec_path = tmp_path / "suite.json"
    write_suite_spec(spec_path)

    validate_suite_spec_main(["--suite-spec", str(spec_path)])
    assert '"schema_version": "sno.smoke_suite_spec_validation.v0"' in capsys.readouterr().out


def test_suite_summary_from_spec_discovers_latest_matching_reports(tmp_path: Path) -> None:
    run_root = tmp_path / "runs"
    spec_path = tmp_path / "suite.json"
    write_suite_spec(spec_path)
    write_run(
        run_root,
        run_id="older_positive",
        created_at="2026-05-15T00:00:00Z",
        model_key="synthetic_key",
        model_id="synthetic",
        prompt_set_id="letters_multitemplate_v0",
        passed=False,
    )
    write_run(
        run_root,
        run_id="latest_positive",
        created_at="2026-05-15T00:01:00Z",
        model_key="synthetic_key",
        model_id="synthetic",
        prompt_set_id="letters_multitemplate_v0",
        passed=True,
    )
    write_run(
        run_root,
        run_id="latest_control",
        created_at="2026-05-15T00:02:00Z",
        model_key="synthetic_key",
        model_id="synthetic",
        prompt_set_id="letters_multitemplate_shuffled_labels_v0",
        passed=False,
    )

    summary = build_suite_summary_from_spec(spec_path, run_root=run_root, created_at="2026-05-15T00:03:00Z")

    assert summary["suite_id"] == "fixture_suite"
    assert summary["passed"] is True
    assert summary["suite_spec"]["schema_version"] == "sno.smoke_suite_spec.v0"
    assert summary["pairs"][0]["pair_id"] == "synthetic_pair"
    assert summary["pairs"][0]["model_key"] == "synthetic_key"
    assert summary["pairs"][0]["expected_layer_indices"] == [0]
    assert summary["pairs"][0]["layer_policy_matched"] is True
    assert summary["pairs"][0]["positive"]["run_id"] == "latest_positive"
    assert summary["pairs"][0]["control"]["run_id"] == "latest_control"


def test_suite_summary_from_spec_ignores_later_wrong_layer_reports(tmp_path: Path) -> None:
    run_root = tmp_path / "runs"
    spec_path = tmp_path / "suite.json"
    write_suite_spec(spec_path)
    spec = json.loads(spec_path.read_text())
    spec["pairs"][0]["expected_layer_indices"] = [6, 12]
    spec_path.write_text(json.dumps(spec))
    write_run(
        run_root,
        run_id="matching_positive",
        created_at="2026-05-15T00:00:00Z",
        model_key="synthetic_key",
        model_id="synthetic",
        prompt_set_id="letters_multitemplate_v0",
        passed=True,
        layer_indices=[6, 12],
    )
    write_run(
        run_root,
        run_id="matching_control",
        created_at="2026-05-15T00:01:00Z",
        model_key="synthetic_key",
        model_id="synthetic",
        prompt_set_id="letters_multitemplate_shuffled_labels_v0",
        passed=False,
        layer_indices=[6, 12],
    )
    write_run(
        run_root,
        run_id="stale_layer_zero_control",
        created_at="2026-05-15T00:02:00Z",
        model_key="synthetic_key",
        model_id="synthetic",
        prompt_set_id="letters_multitemplate_shuffled_labels_v0",
        passed=True,
        layer_indices=[0, 6, 12],
    )

    summary = build_suite_summary_from_spec(spec_path, run_root=run_root, created_at="2026-05-15T00:03:00Z")

    assert summary["passed"] is True
    assert summary["pairs"][0]["expected_layer_indices"] == [6, 12]
    assert summary["pairs"][0]["control"]["run_id"] == "matching_control"
    assert summary["pairs"][0]["control"]["layer_indices"] == [6, 12]


def test_smoke_suite_report_package_preserves_summary_and_claim_class(tmp_path: Path) -> None:
    summary = build_fixture_suite_summary(tmp_path)
    package = build_smoke_suite_report_package(summary)

    assert package["schema_version"] == "sno.report_package.v0"
    assert package["report_kind"] == "exploratory_smoke_suite"
    assert package["evidence_class"] == "EXPLORATORY_SMOKE_SUITE_SUMMARY"
    assert package["claim_classification"] == "exploratory_smoke_suite_only"
    assert package["source_summary"] == summary


def test_smoke_suite_report_markdown_renders_pairs_and_limitations(tmp_path: Path) -> None:
    package = build_smoke_suite_report_package(build_fixture_suite_summary(tmp_path))
    markdown = render_smoke_suite_report_markdown(package)

    assert "# Exploratory Structure-Recovery Smoke Suite Report" in markdown
    assert "| synthetic_pair | synthetic_key | [0] | letters_multitemplate_v0 | [0] | true | letters_multitemplate_shuffled_labels_v0 | [0] | false | true |" in markdown
    assert "exploratory smoke suite report package only; not a validated benchmark" in markdown
    assert "does not validate Projection Shadow" in markdown


def test_write_smoke_suite_report_package_outputs_json_and_markdown(tmp_path: Path) -> None:
    package = build_smoke_suite_report_package(build_fixture_suite_summary(tmp_path))
    output_dir = tmp_path / "package"
    paths = write_smoke_suite_report_package(package, output_dir)

    report_json = json.loads((output_dir / "report.json").read_text())
    report_md = (output_dir / "report.md").read_text()
    assert paths == {"json": str(output_dir / "report.json"), "markdown": str(output_dir / "report.md")}
    assert report_json["report_package_id"] == package["report_package_id"]
    assert "## Failure Taxonomy" in report_md


def test_smoke_suite_report_package_cli_writes_package(tmp_path: Path) -> None:
    summary_path = tmp_path / "suite_summary.json"
    summary_path.write_text(json.dumps(build_fixture_suite_summary(tmp_path)))
    output_dir = tmp_path / "package"

    report_package_main(["--suite-summary", str(summary_path), "--output-dir", str(output_dir)])

    assert (output_dir / "report.json").exists()
    assert (output_dir / "report.md").exists()


def test_validate_smoke_suite_report_package_accepts_rendered_package(tmp_path: Path) -> None:
    package = build_smoke_suite_report_package(build_fixture_suite_summary(tmp_path))
    output_dir = tmp_path / "package"
    write_smoke_suite_report_package(package, output_dir)

    report = validate_smoke_suite_report_package(output_dir)
    assert report["schema_version"] == "sno.smoke_suite_report_package_validation.v0"
    assert report["report_package_id"] == package["report_package_id"]
    assert report["pair_count"] == 1
    assert report["valid"] is True


def test_validate_smoke_suite_report_package_rejects_wrong_claim_class(tmp_path: Path) -> None:
    package = build_smoke_suite_report_package(build_fixture_suite_summary(tmp_path))
    package["claim_classification"] = "benchmark_evidence"
    output_dir = tmp_path / "package"
    write_smoke_suite_report_package(package, output_dir)

    try:
        validate_smoke_suite_report_package(output_dir)
    except ValueError as error:
        assert "claim_classification" in str(error)
    else:
        raise AssertionError("expected wrong claim class to fail validation")


def test_validate_smoke_suite_report_package_rejects_control_passing(tmp_path: Path) -> None:
    package = build_smoke_suite_report_package(build_fixture_suite_summary(tmp_path))
    corrupted = deepcopy(package)
    corrupted["source_summary"]["pairs"][0]["control"]["exploratory_gate_passed"] = True
    output_dir = tmp_path / "package"
    write_smoke_suite_report_package(corrupted, output_dir)

    try:
        validate_smoke_suite_report_package(output_dir)
    except ValueError as error:
        assert "control smoke report must fail" in str(error)
    else:
        raise AssertionError("expected passing control to fail validation")


def test_validate_smoke_suite_report_package_rejects_layer_policy_mismatch(tmp_path: Path) -> None:
    package = build_smoke_suite_report_package(build_fixture_suite_summary(tmp_path))
    corrupted = deepcopy(package)
    corrupted["source_summary"]["pairs"][0]["positive"]["layer_indices"] = [0, 6, 12]
    output_dir = tmp_path / "package"
    write_smoke_suite_report_package(corrupted, output_dir)

    try:
        validate_smoke_suite_report_package(output_dir)
    except ValueError as error:
        assert "positive layer_indices do not match expected layer policy" in str(error)
    else:
        raise AssertionError("expected layer-policy mismatch to fail validation")


def test_validate_smoke_suite_report_package_rejects_missing_layer_policy(tmp_path: Path) -> None:
    package = build_smoke_suite_report_package(build_fixture_suite_summary(tmp_path))
    corrupted = deepcopy(package)
    corrupted["source_summary"]["pairs"][0].pop("expected_layer_indices")
    output_dir = tmp_path / "package"
    write_smoke_suite_report_package(corrupted, output_dir)

    try:
        validate_smoke_suite_report_package(output_dir)
    except ValueError as error:
        assert "must declare expected_layer_indices" in str(error)
    else:
        raise AssertionError("expected missing layer policy to fail validation")


def test_validate_smoke_suite_report_package_rejects_prompt_text_persistence(tmp_path: Path) -> None:
    package = build_smoke_suite_report_package(build_fixture_suite_summary(tmp_path))
    corrupted = deepcopy(package)
    corrupted["source_summary"]["pairs"][0]["positive"]["prompt_text_persisted"] = True
    output_dir = tmp_path / "package"
    write_smoke_suite_report_package(corrupted, output_dir)

    try:
        validate_smoke_suite_report_package(output_dir)
    except ValueError as error:
        assert "must not persist raw prompt text" in str(error)
    else:
        raise AssertionError("expected prompt text persistence to fail validation")


def test_validate_smoke_suite_report_package_cli_emits_validation_report(tmp_path: Path, capsys) -> None:  # type: ignore[no-untyped-def]
    package = build_smoke_suite_report_package(build_fixture_suite_summary(tmp_path))
    output_dir = tmp_path / "package"
    write_smoke_suite_report_package(package, output_dir)

    validate_report_package_main(["--report-dir", str(output_dir)])
    assert '"schema_version": "sno.smoke_suite_report_package_validation.v0"' in capsys.readouterr().out
