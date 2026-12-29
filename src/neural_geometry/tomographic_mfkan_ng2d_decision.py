"""Fail-closed NG-2d pass-or-retire disposition for the tomographic MFKAN line.

Validates the preregistered decision contract
`protocols/measurement_contracts/tomographic_mfkan_ng2d_decision_v0.json` and renders
the pass-or-retire disposition deterministically from digest-bound evidence: the NG-2
comparison report and the sparsity comparison report preserved outside Git. Every
frozen variant must be present; the decision rule is symmetric (any gate pass retains
MFKAN as surrogate observer; an all-hold roster retires it from the tomographic
escalation line pending a separate Z3-scale preregistration with authorized grouped
support). No new model inference, rerun, refit, or gate relaxation is permitted.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

NG2D_SCHEMA_VERSION = "sno.tomographic_mfkan_ng2d_decision.v0"
NG2D_CONTRACT_ID = "tomographic_mfkan_ng2d_decision_v0"
NG2D_GATE_ID = "tomographic_mfkan_escalation_gate_v0"
REQUIRED_GATE_CHECKS = [
    "primary_beats_role_rate",
    "grouped_model_beats_mlp_baseline",
    "grouped_family_beats_mlp_baseline",
]
FROZEN_VARIANT_ROSTER = [
    "baseline",
    "bernoulli_objective",
    "firing_rate_cap_0.5_w5.0",
    "bernoulli_firing_rate_cap_0.5_w5.0",
    "bernoulli_combined_l1_0.01_cap_0.5_w5.0",
    "bernoulli_nested_platt",
    "bernoulli_nested_isotonic",
]
PASS_DISPOSITION = "pass_retained_as_surrogate_observer"
RETIRE_DISPOSITION = "retired_from_tomographic_observer_line_pending_z3"
AUTHORIZED_DISPOSITIONS = (PASS_DISPOSITION, RETIRE_DISPOSITION)
DISPOSITION_RECEIPT_SCHEMA = "sno.tomographic_mfkan_ng2d_disposition_receipt.v0"
VALIDATION_SCHEMA = "sno.tomographic_mfkan_ng2d_decision_validation.v0"

DOC_BINDINGS = ("ng2_evaluation_doc", "sparsity_ablation_doc")
LAB_BINDINGS = (
    "ng2_comparison_report",
    "sparsity_comparison_report",
    "surrogate_dataset",
    "training_contract",
    "baseline_observer",
)
REQUIRED_AUTHORIZATION_FLAGS = (
    "new_model_inference_authorized",
    "z3_support_generation_authorized",
    "gate_relaxation_authorized",
    "rerun_authorized",
    "execution_authorized",
)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _require_mapping(value: Any, label: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"NG-2d decision contract requires a mapping for {label}")
    return value


def _require_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(
        char not in "0123456789abcdef" for char in value
    ):
        raise ValueError(f"NG-2d decision contract requires a lowercase sha256 for {label}")
    return value


def _verify_bound_file(root: Path, binding: Mapping[str, Any], *, key: str, label: str) -> Path:
    if set(binding) != {key, "file_sha256"}:
        raise ValueError(f"NG-2d binding keys drifted for {label}")
    relative = binding.get(key)
    if not isinstance(relative, str) or not relative or Path(relative).is_absolute():
        raise ValueError(f"NG-2d binding requires a relative path for {label}")
    path = (root / relative).resolve()
    path.relative_to(root.resolve())
    if not path.is_file():
        raise ValueError(f"NG-2d missing bound artifact: {path}")
    if _sha256_file(path) != _require_sha256(binding.get("file_sha256"), label):
        raise ValueError(f"NG-2d bound artifact digest drifted: {label}")
    return path


def validate_ng2d_decision_contract(
    contract: Mapping[str, Any],
    *,
    repo_root: Path,
) -> dict[str, Any]:
    """Validate the preregistered NG-2d decision contract structure fail-closed."""
    if (
        contract.get("schema_version") != NG2D_SCHEMA_VERSION
        or contract.get("contract_id") != NG2D_CONTRACT_ID
        or contract.get("contract_status") != "preregistered_disposition_decision"
        or contract.get("evidence_stage") != "E1"
        or contract.get("evidence_stage_ceiling") != "E2"
        or contract.get("claim_classification") != "diagnostic_disposition_not_model_evidence"
    ):
        raise ValueError("unsupported NG-2d decision contract identity")

    rule = _require_mapping(contract.get("decision_rule"), "decision rule")
    if (
        rule.get("rule_id") != "ng2d_pass_or_retire"
        or rule.get("gate_id") != NG2D_GATE_ID
        or rule.get("pass_condition") != "any_frozen_variant_gate_pass"
        or rule.get("required_gate_checks") != REQUIRED_GATE_CHECKS
        or rule.get("retire_condition") != "all_frozen_variants_gate_hold"
        or rule.get("retirement_scope") != "tomographic_surrogate_observer_escalation_line"
        or set(rule.get("retained_roles", []))
        != {"diagnostic_runner", "dkm_orion_continuous_regression_component"}
        or rule.get("reopening_condition")
        != "separate_z3_scale_preregistration_with_authorized_grouped_support"
        or rule.get("gate_relaxation_permitted") is not False
        or rule.get("rerun_or_refit_permitted") is not False
        or rule.get("new_model_inference_permitted") is not False
    ):
        raise ValueError("NG-2d decision rule drifted")

    if contract.get("frozen_variant_roster") != FROZEN_VARIANT_ROSTER:
        raise ValueError("NG-2d frozen variant roster drifted")

    authorization = _require_mapping(contract.get("authorization"), "authorization")
    if set(authorization) != set(REQUIRED_AUTHORIZATION_FLAGS) or any(
        authorization.get(flag) is not False for flag in REQUIRED_AUTHORIZATION_FLAGS
    ):
        raise ValueError("NG-2d authorization flags must all be false")

    evidence = _require_mapping(contract.get("frozen_evidence"), "frozen evidence")
    if set(evidence) != set(DOC_BINDINGS) | set(LAB_BINDINGS):
        raise ValueError("NG-2d frozen evidence inventory drifted")
    for name in DOC_BINDINGS:
        _verify_bound_file(repo_root, evidence[name], key="path", label=name)

    outcome = _require_mapping(contract.get("expected_outcome"), "expected outcome")
    if (
        outcome.get("disposition") != "computed_by_validator_from_bound_evidence"
        or set(outcome.get("authorized_dispositions", [])) != set(AUTHORIZED_DISPOSITIONS)
        or "no retry" not in str(outcome.get("outcome_preservation", ""))
    ):
        raise ValueError("NG-2d expected outcome block drifted")

    claims = contract.get("claims_not_supported")
    if not isinstance(claims, list) or not all(isinstance(c, str) and c for c in claims):
        raise ValueError("NG-2d unsupported-claim inventory is missing")

    return {
        "schema_version": VALIDATION_SCHEMA,
        "valid": True,
        "contract_id": NG2D_CONTRACT_ID,
        "gate_id": NG2D_GATE_ID,
        "frozen_variant_count": len(FROZEN_VARIANT_ROSTER),
        "docs_verified": True,
        "lab_evidence_bound": sorted(LAB_BINDINGS),
        "execution_authorized": False,
    }


def _variant_verdicts(sparsity_report: Mapping[str, Any]) -> dict[str, bool]:
    variants = _require_mapping(sparsity_report.get("variants"), "sparsity variants")
    if set(variants) != set(FROZEN_VARIANT_ROSTER):
        raise ValueError("NG-2d sparsity report variant roster drifted")
    verdicts: dict[str, bool] = {}
    for name in FROZEN_VARIANT_ROSTER:
        variant = _require_mapping(variants[name], f"variant {name}")
        gate = _require_mapping(variant.get("decision_gate"), f"variant {name} gate")
        passed = gate.get("passed")
        if not isinstance(passed, bool):
            raise ValueError(f"NG-2d variant {name} gate verdict is not boolean")
        if gate.get("decision") not in {"hold_mfkan_as_diagnostic_runner", None} and not passed:
            raise ValueError(f"NG-2d variant {name} gate decision drifted")
        verdicts[name] = passed
    return verdicts


def render_ng2d_disposition(
    contract: Mapping[str, Any],
    *,
    repo_root: Path,
    lab_root: Path,
) -> dict[str, Any]:
    """Render the pass-or-retire disposition from digest-bound evidence."""
    report = validate_ng2d_decision_contract(contract, repo_root=repo_root)
    evidence = contract["frozen_evidence"]

    artifact_paths: dict[str, Path] = {}
    for name in LAB_BINDINGS:
        artifact_paths[name] = _verify_bound_file(
            lab_root, evidence[name], key="lab_relative_path", label=name
        )

    sparsity_report = _load_json(artifact_paths["sparsity_comparison_report"])
    if (
        sparsity_report.get("schema_version")
        != "sno.tomographic_mfkan_sparsity_comparison.v0"
    ):
        raise ValueError("NG-2d sparsity report schema drifted")
    verdicts = _variant_verdicts(sparsity_report)

    ng2_report = _load_json(artifact_paths["ng2_comparison_report"])
    mlp = _require_mapping(ng2_report.get("mlp_baseline_comparison"), "MLP baseline")
    if mlp.get("fail_closed") is not True:
        raise ValueError("NG-2d MLP baseline comparison must remain fail-closed")
    deltas = _require_mapping(mlp.get("deltas_mfkan_minus_mlp"), "MFKAN-minus-MLP deltas")
    if any(
        float(deltas[key]) >= 0.0
        for key in ("grouped_model_accuracy", "grouped_family_accuracy", "primary_accuracy")
    ):
        raise ValueError("NG-2d bound evidence no longer shows the MLP baseline ahead")
    gate = _require_mapping(ng2_report.get("decision_gate"), "NG-2 decision gate")
    if gate.get("passed") is not False or gate.get("decision") != "hold_mfkan_as_diagnostic_runner":
        raise ValueError("NG-2d bound NG-2 gate verdict drifted")

    any_pass = any(verdicts.values())
    disposition = PASS_DISPOSITION if any_pass else RETIRE_DISPOSITION
    return {
        "schema_version": DISPOSITION_RECEIPT_SCHEMA,
        "contract_id": NG2D_CONTRACT_ID,
        "gate_id": NG2D_GATE_ID,
        "disposition": disposition,
        "variant_gate_verdicts": verdicts,
        "mlp_baseline": {
            "primary_accuracy": mlp.get("primary_accuracy"),
            "grouped_model_accuracy": mlp.get("grouped_model_accuracy"),
            "grouped_family_accuracy": mlp.get("grouped_family_accuracy"),
            "deltas_mfkan_minus_mlp": dict(deltas),
        },
        "bound_artifacts": {
            name: evidence[name]["file_sha256"] for name in sorted(LAB_BINDINGS)
        },
        "outcome_preservation": contract["expected_outcome"]["outcome_preservation"],
        "reopening_condition": contract["decision_rule"]["reopening_condition"],
        "retained_roles": contract["decision_rule"]["retained_roles"],
        "validation": report,
        "execution_authorized": False,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--contract",
        type=Path,
        default=Path("protocols/measurement_contracts/tomographic_mfkan_ng2d_decision_v0.json"),
    )
    parser.add_argument("--lab-root", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    repo_root = args.repo_root.resolve()
    contract_path = (
        args.contract if args.contract.is_absolute() else (repo_root / args.contract)
    ).resolve()
    contract = _load_json(contract_path)

    if args.lab_root is None:
        report = validate_ng2d_decision_contract(contract, repo_root=repo_root)
    else:
        report = render_ng2d_disposition(
            contract, repo_root=repo_root, lab_root=args.lab_root.resolve()
        )
    rendered = json.dumps(report, indent=2, sort_keys=True) + "\n"
    if args.output is not None:
        if args.output.exists():
            raise SystemExit("disposition output must be absent")
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
