from __future__ import annotations

from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
PLAN_PATH = REPO_ROOT / "docs" / "plans" / "horizon-neural-tomography-quantum-geometry-program.md"


def read_plan() -> str:
    return PLAN_PATH.read_text(encoding="utf-8")


def test_horizon_oster_program_has_required_research_contract_sections() -> None:
    text = read_plan()

    for heading in [
        "## Goal",
        "## Boundary",
        "## Non-goals",
        "## Assumptions",
        "## Evidence class",
        "## Program layers",
        "## OSTER v0 object model",
        "## Quantum workstream",
        "## Quantum integration rule",
        "## First executable wedge",
        "## Validation path",
        "## Rollback",
    ]:
        assert heading in text


def test_horizon_oster_program_preserves_claim_boundaries() -> None:
    text = read_plan()

    required_boundaries = [
        "does not establish SNO validity",
        "claims of quantum advantage",
        "claims that a reconstructed geometry is the true latent geometry",
        "hardware quantum jobs without a named classical baseline",
        "visualizations as validation",
        "not advantage or production evidence",
        "The next implementation should not be quantum",
    ]
    for boundary in required_boundaries:
        assert boundary in text


def test_horizon_oster_program_defines_partial_geography_object_model() -> None:
    text = read_plan()

    for object_name in [
        "ModelSpec",
        "PromptSpec",
        "TomographyObservation",
        "PartialGeography",
        "CandidateGeometry",
        "ReconstructionAttempt",
        "QuantumJobRecord",
    ]:
        assert f"### `{object_name}`" in text

    assert "observed, derived, inferred, and forecast structure" in text
    assert "measurement/projection operator" in text
    assert "measurement uncertainty" in text
    assert "provenance" in text


def test_horizon_oster_program_keeps_quantum_branch_falsifiable_and_optional() -> None:
    text = read_plan()

    required_quantum_controls = [
        "Quantum enters only as an optional comparison layer",
        "named classical baseline",
        "simulator/noise sensitivity",
        "kernel comparison",
        "small QUBO/Ising assembly",
        "variational classifier/regressor",
        "toy amplitude-estimation prototype",
    ]
    for control in required_quantum_controls:
        assert control in text


def test_horizon_oster_program_has_no_affirmative_claim_upgrade_language() -> None:
    unsafe_phrases = [
        "validated sno",
        "proves topology recovery",
        "production ready",
        "steering safe",
        "quantum advantage",
        "true latent geometry",
        "causal proof",
        "dssm truth",
    ]
    safe_markers = (
        "no ",
        "not ",
        "without ",
        "does not ",
        "do not ",
        "out of scope",
        "claims of ",
        "claims that ",
        "forbidden",
        "reject",
        "avoid",
    )

    for line_number, line in enumerate(read_plan().splitlines(), start=1):
        normalized = line.lower()
        for phrase in unsafe_phrases:
            if phrase in normalized:
                assert any(marker in normalized for marker in safe_markers), f"unsafe affirmative claim at line {line_number}: {line}"
