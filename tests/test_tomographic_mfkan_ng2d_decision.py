from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import pytest

from neural_geometry.tomographic_mfkan_ng2d_decision import (
    FROZEN_VARIANT_ROSTER,
    NG2D_CONTRACT_ID,
    PASS_DISPOSITION,
    RETIRE_DISPOSITION,
    main,
    render_ng2d_disposition,
    validate_ng2d_decision_contract,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
CONTRACT_PATH = (
    REPO_ROOT / "protocols/measurement_contracts/tomographic_mfkan_ng2d_decision_v0.json"
)


def _load_contract() -> dict:
    return json.loads(CONTRACT_PATH.read_text(encoding="utf-8"))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def _sparsity_report(*, all_hold: bool = True) -> dict:
    variants = {}
    for name in FROZEN_VARIANT_ROSTER:
        variants[name] = {
            "decision_gate": {
                "passed": (not all_hold) and name == "baseline",
                "decision": "hold_mfkan_as_diagnostic_runner",
            },
            "primary_accuracy": 0.733333,
            "leave_one_model_out_mean_accuracy": 0.925,
            "leave_one_family_out_mean_accuracy": 0.86875,
        }
    return {
        "schema_version": "sno.tomographic_mfkan_sparsity_comparison.v0",
        "claim_classification": "tomographic_mfkan_sparsity_comparison_not_model_evidence",
        "variants": variants,
    }


def _ng2_report() -> dict:
    return {
        "schema_version": "sno.tomographic_mfkan_comparison.v0",
        "decision_gate": {"passed": False, "decision": "hold_mfkan_as_diagnostic_runner"},
        "mlp_baseline_comparison": {
            "fail_closed": True,
            "primary_accuracy": 0.983333,
            "primary_brier_score": 0.022678,
            "grouped_model_accuracy": 0.975,
            "grouped_family_accuracy": 0.8875,
            "deltas_mfkan_minus_mlp": {
                "primary_accuracy": -0.25,
                "primary_brier_score": 0.191,
                "grouped_model_accuracy": -0.05,
                "grouped_family_accuracy": -0.01875,
            },
        },
    }


def _fixture_lab(contract: dict, tmp_path: Path, *, all_hold: bool = True) -> Path:
    lab_root = tmp_path / "lab"
    artifacts = {
        "ng2_comparison_report": _ng2_report(),
        "sparsity_comparison_report": _sparsity_report(all_hold=all_hold),
        "surrogate_dataset": {"schema_version": "sno.tomographic_surrogate_dataset.v0", "row_count": 120},
        "training_contract": {"schema_version": "sno.tomographic_mfkan_training_contract.v0"},
        "baseline_observer": {"schema_version": "sno.tomographic_baseline_observer.v0"},
    }
    for name, payload in artifacts.items():
        binding = contract["frozen_evidence"][name]
        target = lab_root / binding["lab_relative_path"]
        _write_json(target, payload)
        binding["file_sha256"] = _sha256(target)
    return lab_root


def test_ng2d_contract_validates_structure_and_docs() -> None:
    report = validate_ng2d_decision_contract(_load_contract(), repo_root=REPO_ROOT)
    assert report["valid"] is True
    assert report["contract_id"] == NG2D_CONTRACT_ID
    assert report["frozen_variant_count"] == 7
    assert report["docs_verified"] is True
    assert report["execution_authorized"] is False


def test_ng2d_contract_rejection_paths() -> None:
    base = _load_contract()

    self_auth = copy.deepcopy(base)
    self_auth["authorization"]["rerun_authorized"] = True
    with pytest.raises(ValueError, match="authorization flags must all be false"):
        validate_ng2d_decision_contract(self_auth, repo_root=REPO_ROOT)

    gate_drift = copy.deepcopy(base)
    gate_drift["decision_rule"]["gate_id"] = "tomographic_mfkan_escalation_gate_v1"
    with pytest.raises(ValueError, match="decision rule drifted"):
        validate_ng2d_decision_contract(gate_drift, repo_root=REPO_ROOT)

    relaxed = copy.deepcopy(base)
    relaxed["decision_rule"]["gate_relaxation_permitted"] = True
    with pytest.raises(ValueError, match="decision rule drifted"):
        validate_ng2d_decision_contract(relaxed, repo_root=REPO_ROOT)

    roster_drift = copy.deepcopy(base)
    roster_drift["frozen_variant_roster"] = roster_drift["frozen_variant_roster"][:-1]
    with pytest.raises(ValueError, match="variant roster drifted"):
        validate_ng2d_decision_contract(roster_drift, repo_root=REPO_ROOT)

    doc_tamper = copy.deepcopy(base)
    doc_tamper["frozen_evidence"]["ng2_evaluation_doc"]["file_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="digest drifted"):
        validate_ng2d_decision_contract(doc_tamper, repo_root=REPO_ROOT)


def test_ng2d_disposition_renders_retire_from_bound_evidence(tmp_path: Path) -> None:
    contract = _load_contract()
    lab_root = _fixture_lab(contract, tmp_path)
    disposition = render_ng2d_disposition(contract, repo_root=REPO_ROOT, lab_root=lab_root)
    assert disposition["schema_version"] == "sno.tomographic_mfkan_ng2d_disposition_receipt.v0"
    assert disposition["disposition"] == RETIRE_DISPOSITION
    assert disposition["variant_gate_verdicts"] == {name: False for name in FROZEN_VARIANT_ROSTER}
    assert disposition["execution_authorized"] is False
    assert disposition["reopening_condition"] == (
        "separate_z3_scale_preregistration_with_authorized_grouped_support"
    )


def test_ng2d_disposition_is_symmetric_and_fail_closed(tmp_path: Path) -> None:
    contract = _load_contract()
    lab_root = _fixture_lab(contract, tmp_path, all_hold=False)
    disposition = render_ng2d_disposition(contract, repo_root=REPO_ROOT, lab_root=lab_root)
    assert disposition["disposition"] == PASS_DISPOSITION

    tampered = copy.deepcopy(contract)
    lab_root2 = _fixture_lab(tampered, tmp_path / "second")
    sparsity_path = lab_root2 / tampered["frozen_evidence"]["sparsity_comparison_report"]["lab_relative_path"]
    sparsity_path.write_text(
        json.dumps({"schema_version": "sno.tomographic_mfkan_sparsity_comparison.v0", "variants": {}}),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="digest drifted"):
        render_ng2d_disposition(tampered, repo_root=REPO_ROOT, lab_root=lab_root2)


def test_ng2d_disposition_rejects_mlp_delta_drift(tmp_path: Path) -> None:
    contract = _load_contract()
    lab_root = _fixture_lab(contract, tmp_path)
    ng2_path = lab_root / contract["frozen_evidence"]["ng2_comparison_report"]["lab_relative_path"]
    report = json.loads(ng2_path.read_text(encoding="utf-8"))
    report["mlp_baseline_comparison"]["deltas_mfkan_minus_mlp"]["grouped_model_accuracy"] = 0.01
    ng2_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    contract["frozen_evidence"]["ng2_comparison_report"]["file_sha256"] = _sha256(ng2_path)
    with pytest.raises(ValueError, match="MLP baseline ahead"):
        render_ng2d_disposition(contract, repo_root=REPO_ROOT, lab_root=lab_root)


def test_ng2d_cli_structure_validation(capsys) -> None:  # type: ignore[no-untyped-def]
    rc = main(["--repo-root", str(REPO_ROOT)])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["valid"] is True
    assert out["contract_id"] == NG2D_CONTRACT_ID
