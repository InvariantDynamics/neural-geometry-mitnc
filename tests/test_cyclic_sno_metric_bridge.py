from __future__ import annotations

import json
from pathlib import Path

import pytest

from neural_geometry.cyclic_sno_metric_bridge import build_adapter_from_cyclic_bridge_source, main
from neural_geometry.sno_metric_adapter import validate_model_facing_metric_adapter


FIXTURE = Path(__file__).parent / "fixtures" / "sno_metric_adapter" / "cyclic_bridge_source_v0.json"
MANIFEST = Path(__file__).parent / "fixtures" / "sno_metric_adapter" / "cyclic_metric_bundle_manifest_v0.json"


def load_fixture() -> dict[str, object]:
    return json.loads(FIXTURE.read_text())


def load_manifest() -> dict[str, object]:
    return json.loads(MANIFEST.read_text())


def test_cyclic_bridge_builds_valid_adapter_from_aggregate_summary() -> None:
    adapter = build_adapter_from_cyclic_bridge_source(load_fixture(), prompt_set_id="weekdays_v0", manifest=load_manifest())

    validation = validate_model_facing_metric_adapter(adapter)

    assert validation["valid"] is True
    assert adapter["observer_frame"]["projection"] == "cyclic_metric_bundle_prompt_set:weekdays_v0"
    assert adapter["distance_summary"]["source_layer_index"] == 1
    assert adapter["canonical_metrics"]["metrics"]["PSE"]["value"] == pytest.approx(1 / 3)


def test_cyclic_bridge_rejects_raw_distance_matrix() -> None:
    source = load_fixture()
    source["distance_summaries_by_prompt_set"]["weekdays_v0"][0]["cosine_distance_matrix"] = [[0.0, 1.0], [1.0, 0.0]]  # type: ignore[index]

    with pytest.raises(ValueError, match="prohibited raw payload keys"):
        build_adapter_from_cyclic_bridge_source(source, prompt_set_id="weekdays_v0", manifest=load_manifest())


def test_cyclic_bridge_rejects_missing_prompt_set() -> None:
    with pytest.raises(ValueError, match="requested prompt_set_id"):
        build_adapter_from_cyclic_bridge_source(load_fixture(), prompt_set_id="missing_v0", manifest=load_manifest())


def test_cyclic_bridge_requires_artifact_manifest_for_metric_bundle_payload() -> None:
    with pytest.raises(ValueError, match="metric_bundle_artifact_ref requires"):
        build_adapter_from_cyclic_bridge_source(load_fixture(), prompt_set_id="weekdays_v0")


def test_cyclic_bridge_cli_writes_adapter_outside_repo(tmp_path: Path) -> None:
    output = tmp_path / "adapter.json"

    main(
        [
            "--cyclic-summary",
            str(FIXTURE),
            "--metric-bundle-manifest",
            str(MANIFEST),
            "--prompt-set-id",
            "weekdays_v0",
            "--output",
            str(output),
        ]
    )

    adapter = json.loads(output.read_text())
    assert validate_model_facing_metric_adapter(adapter)["valid"] is True
