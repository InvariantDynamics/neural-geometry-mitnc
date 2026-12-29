from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from neural_geometry import inkling2_experiment_contract as contract_module
from neural_geometry.inkling2_experiment_contract import (
    CONTRACT_CANONICAL_SHA256,
    CONTRACT_PATH,
    canonical_json_sha256,
    main,
    validate_inkling2_experiment_contract,
)

ROOT = Path(__file__).resolve().parents[1]


def _load_contract() -> dict:
    return json.loads((ROOT / CONTRACT_PATH).read_text(encoding="utf-8"))


def _validate_with_matching_digest(
    monkeypatch: pytest.MonkeyPatch, payload: dict
) -> None:
    monkeypatch.setattr(
        contract_module,
        "CONTRACT_CANONICAL_SHA256",
        canonical_json_sha256(payload),
    )
    validate_inkling2_experiment_contract(payload)


def test_contract_validates_and_reports_no_authority() -> None:
    report = validate_inkling2_experiment_contract(_load_contract())
    assert report["valid"] is True
    assert report["contract_id"] == "neural_geometry_inkling2_mini_experiment_set_v1"
    assert report["canonical_sha256"] == CONTRACT_CANONICAL_SHA256
    assert report["model_id"] == "Inkling-2-Mini-oQ4e-mtp"
    assert report["visit_count"] == 48
    assert report["measurement_cell_count"] == 9
    assert report["opened_group_count"] == 26
    assert report["sealed_replication_group_count"] == 4
    assert report["formal_v1_metric_names"] == [
        "PSE_v1",
        "Spearman_fidelity",
        "LGD_v1",
        "neighbor_edge_recall",
    ]
    assert report["execution_authorized"] is False


def test_contract_rejects_canonical_digest_tampering() -> None:
    tampered = _load_contract()
    tampered["authorization"]["execution_authorized"] = True
    with pytest.raises(ValueError, match="canonical digest drifted"):
        validate_inkling2_experiment_contract(tampered)


def test_contract_rejects_authorization_cell_metric_model_roster_tampering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    base = _load_contract()

    authorized = copy.deepcopy(base)
    authorized["authorization"]["execution_authorized"] = True
    with pytest.raises(ValueError, match="authorization flags false"):
        _validate_with_matching_digest(monkeypatch, authorized)

    claim_ready = copy.deepcopy(base)
    claim_ready["scientific_claim_ready"] = True
    with pytest.raises(ValueError, match="must not be claim ready"):
        validate_inkling2_experiment_contract(claim_ready)

    cell_drift = copy.deepcopy(base)
    cell_drift["cells"][0]["source_visit"] = 7
    with pytest.raises(ValueError, match="cells drifted"):
        _validate_with_matching_digest(monkeypatch, cell_drift)

    metric_drift = copy.deepcopy(base)
    metric_drift["formal_v1_metrics"]["metric_names"] = [
        "PS",
        "SO",
        "LGD",
        "PSE",
    ]
    with pytest.raises(ValueError, match="metric names drifted"):
        _validate_with_matching_digest(monkeypatch, metric_drift)

    model_drift = copy.deepcopy(base)
    model_drift["model_binding"]["file_digests"]["config.json"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="model file digests drifted"):
        _validate_with_matching_digest(monkeypatch, model_drift)

    roster_drift = copy.deepcopy(base)
    roster_drift["prompt_roster_binding"]["replication_opened"] = True
    with pytest.raises(ValueError, match="prompt roster drifted"):
        _validate_with_matching_digest(monkeypatch, roster_drift)

    gate_drift = copy.deepcopy(base)
    gate_drift["analysis_gates"]["g4_style_map_fit"]["minimum_groups_within_tolerance"] = 1
    with pytest.raises(ValueError, match="map-fit gate drifted"):
        _validate_with_matching_digest(monkeypatch, gate_drift)


def test_cli_contract_validator_prints_report(capsys) -> None:  # type: ignore[no-untyped-def]
    assert main(["--contract", str(ROOT / CONTRACT_PATH)]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["valid"] is True
    assert report["execution_authorized"] is False
