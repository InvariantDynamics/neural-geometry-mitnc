from __future__ import annotations

import json
from pathlib import Path

import pytest

from neural_geometry.cyclic_sno_metric_adapter_package import (
    CYCLIC_SNO_ADAPTER_PACKAGE_SCHEMA_VERSION,
    build_adapter_package,
    main,
    validate_adapter_package,
    validate_main,
)
from neural_geometry.sno_metric_adapter import validate_model_facing_metric_adapter


FIXTURE_DIR = Path(__file__).parent / "fixtures" / "sno_metric_adapter"
METRIC_BUNDLE = FIXTURE_DIR / "cyclic_bridge_source_v0.json"
MANIFEST = FIXTURE_DIR / "cyclic_metric_bundle_manifest_v0.json"


def load_json(path: Path) -> dict[str, object]:
    return json.loads(path.read_text())


def test_cyclic_sno_adapter_package_writes_index_and_adapters(tmp_path: Path) -> None:
    package = build_adapter_package(
        metric_bundle=load_json(METRIC_BUNDLE),
        metric_bundle_manifest=load_json(MANIFEST),
        prompt_set_ids=["weekdays_v0"],
        metrics=["cosine_distance", "euclidean_distance"],
        output_dir=tmp_path,
    )

    assert package["schema_version"] == CYCLIC_SNO_ADAPTER_PACKAGE_SCHEMA_VERSION
    assert package["adapter_count"] == 2
    index = json.loads((tmp_path / "adapter_index.json").read_text())
    assert index["adapter_count"] == 2
    for adapter_ref in index["adapters"]:
        adapter = json.loads((tmp_path / adapter_ref["path"]).read_text())
        assert validate_model_facing_metric_adapter(adapter)["valid"] is True
    validation = validate_adapter_package(tmp_path)
    assert validation["valid"] is True
    assert validation["validated_adapter_count"] == 2


def test_cyclic_sno_adapter_package_rejects_missing_prompt_set(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requested prompt_set_id"):
        build_adapter_package(
            metric_bundle=load_json(METRIC_BUNDLE),
            metric_bundle_manifest=load_json(MANIFEST),
            prompt_set_ids=["missing_v0"],
            metrics=["cosine_distance"],
            output_dir=tmp_path,
        )


def test_cyclic_sno_adapter_package_cli_writes_outside_repo(tmp_path: Path) -> None:
    output_dir = tmp_path / "package"

    main(
        [
            "--metric-bundle",
            str(METRIC_BUNDLE),
            "--metric-bundle-manifest",
            str(MANIFEST),
            "--prompt-set",
            "weekdays_v0",
            "--output-dir",
            str(output_dir),
        ]
    )

    index = json.loads((output_dir / "adapter_index.json").read_text())
    assert index["adapter_count"] == 1


def test_cyclic_sno_adapter_package_validator_cli_accepts_valid_package(tmp_path: Path) -> None:
    output_dir = tmp_path / "package"
    main(
        [
            "--metric-bundle",
            str(METRIC_BUNDLE),
            "--metric-bundle-manifest",
            str(MANIFEST),
            "--prompt-set",
            "weekdays_v0",
            "--output-dir",
            str(output_dir),
        ]
    )

    validate_main(["--package-dir", str(output_dir)])


def test_cyclic_sno_adapter_package_validator_rejects_adapter_escape(tmp_path: Path) -> None:
    output_dir = tmp_path / "package"
    build_adapter_package(
        metric_bundle=load_json(METRIC_BUNDLE),
        metric_bundle_manifest=load_json(MANIFEST),
        prompt_set_ids=["weekdays_v0"],
        metrics=["cosine_distance"],
        output_dir=output_dir,
    )
    index_path = output_dir / "adapter_index.json"
    index = json.loads(index_path.read_text())
    index["adapters"][0]["path"] = "../escaped.json"
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")

    validation = validate_adapter_package(output_dir)

    assert validation["valid"] is False
    assert "adapter_path_escapes_package_dir" in validation["errors"]


def test_cyclic_sno_adapter_package_validator_rejects_duplicate_pair(tmp_path: Path) -> None:
    output_dir = tmp_path / "package"
    build_adapter_package(
        metric_bundle=load_json(METRIC_BUNDLE),
        metric_bundle_manifest=load_json(MANIFEST),
        prompt_set_ids=["weekdays_v0"],
        metrics=["cosine_distance"],
        output_dir=output_dir,
    )
    index_path = output_dir / "adapter_index.json"
    index = json.loads(index_path.read_text())
    index["adapters"].append(dict(index["adapters"][0]))
    index["adapter_count"] = 2
    index_path.write_text(json.dumps(index, indent=2, sort_keys=True) + "\n")

    validation = validate_adapter_package(output_dir)

    assert validation["valid"] is False
    assert "duplicate_prompt_set_metric_pair" in validation["errors"]
