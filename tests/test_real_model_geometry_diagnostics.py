from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "run_real_model_geometry_diagnostics.py"


def _load_script_module():  # type: ignore[no-untyped-def]
    spec = importlib.util.spec_from_file_location(
        "run_real_model_geometry_diagnostics", SCRIPT_PATH
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _synthetic_inputs(module):  # type: ignore[no-untyped-def]
    count = 7
    angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
    representation = np.column_stack(
        [np.cos(angles), np.sin(angles), 0.1 * np.cos(2.0 * angles)]
    )
    distributions = []
    for index in range(count):
        weights = np.zeros(count, dtype=np.float64)
        weights[index] = 0.8
        weights[(index + 1) % count] = 0.15
        weights[(index - 1) % count] = 0.05
        distributions.append(weights.tolist())
    return representation, distributions


def test_pure_summary_path_is_deterministic_and_metadata_only() -> None:
    module = _load_script_module()
    representation, distributions = _synthetic_inputs(module)

    first = module.build_prompt_set_report(
        prompt_set_id="synthetic_cycle",
        prompt_set_file_sha256="0" * 64,
        representation=representation,
        behavior_distributions=distributions,
        layer_index=24,
        layer_count=24,
    )
    second = module.build_prompt_set_report(
        prompt_set_id="synthetic_cycle",
        prompt_set_file_sha256="0" * 64,
        representation=representation,
        behavior_distributions=distributions,
        layer_index=24,
        layer_count=24,
    )
    assert module.serialize_report(first) == module.serialize_report(second)

    report = module.build_model_report(
        model_id="synthetic/pythia-tiny",
        revision="a" * 40,
        model_config_sha256="b" * 64,
        hidden_layer_count=24,
        hidden_size=3,
        prompt_set_reports=[first],
    )
    rendered = module.serialize_report(report)
    assert rendered == module.serialize_report(report)
    module.assert_no_forbidden_payload(report)

    lowered = rendered.lower()
    for marker in module.FORBIDDEN_PAYLOAD_MARKERS:
        assert marker not in lowered
    assert "synthetic_cycle" in rendered
    homology = first["persistent_homology"]
    assert homology["max_dim"] == 1
    assert homology["beta_0"] == 1
    assert isinstance(homology["beta_1"], int)
    assert homology["filtration_rule"] == module.FILTRATION_RULE
    alignment = first["behavior_alignment"]
    assert alignment["behavior_metric"] == "hellinger"
    assert -1.0 <= alignment["matched"]["rho_geo"] <= 1.0
    assert -1.0 <= alignment["shuffled_control"]["rho_geo"] <= 1.0
    assert "representation_sha256" in first
    assert "representation" not in first
    assert "hidden_states" not in first
    assert "logits" not in first


def test_combined_summary_retains_negative_results_and_is_deterministic(tmp_path: Path) -> None:
    module = _load_script_module()
    report_path = tmp_path / "pythia-tiny.json"
    negative_report = module.build_model_report(
        model_id="synthetic/pythia-tiny",
        revision="a" * 40,
        model_config_sha256="b" * 64,
        hidden_layer_count=24,
        hidden_size=3,
        prompt_set_reports=[
            {
                "prompt_set_id": "synthetic_cycle",
                "prompt_count": 7,
                "persistent_homology": {
                    "max_edge_length": 1.5,
                    "beta_0": 1,
                    "beta_1": 0,
                },
                "behavior_alignment": {
                    "matched": {"rho_geo": -0.25},
                    "shuffled_control": {"rho_geo": -0.5},
                    "matched_beats_shuffled": True,
                },
            }
        ],
    )
    rendered = module.serialize_report(negative_report)
    report_path.write_text(rendered, encoding="utf-8")
    entry = module._summary_entry(
        "synthetic/pythia-tiny", report_path, negative_report
    )
    first = module.build_combined_summary([entry])
    second = module.build_combined_summary([entry])
    assert module.serialize_report(first) == module.serialize_report(second)
    assert first["all_models_completed"] is True
    assert first["completed_model_count"] == 1
    row = first["models"][0]["prompt_sets"][0]
    assert row["negative_beta_1_zero"] is True
    assert row["negative_matched_not_positive"] is True
    assert row["matched_rho_geo"] == -0.25
    assert module._summary_entry(
        "synthetic/pythia-tiny", report_path, negative_report
    )["report_sha256"] == first["models"][0]["report_sha256"]


def test_assert_no_forbidden_payload_rejects_raw_fields() -> None:
    module = _load_script_module()
    with pytest.raises(ValueError, match="forbidden raw payload"):
        module.assert_no_forbidden_payload({"prompt_text": "should never be persisted"})
    with pytest.raises(ValueError, match="forbidden raw payload"):
        module.assert_no_forbidden_payload({"nested": [{"raw_logits": [0.1, 0.2]}]})


def test_main_refuses_to_write_inside_repository(tmp_path: Path) -> None:
    module = _load_script_module()
    inside = ROOT / "tmp-real-model-geometry-diagnostics-should-not-exist"
    assert not inside.exists()
    with pytest.raises(RuntimeError, match="inside repo"):
        module.main(["--output", str(inside)])
    assert not inside.exists()
