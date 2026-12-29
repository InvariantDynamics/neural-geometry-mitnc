from __future__ import annotations

from pathlib import Path

REVIEW_PATH = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "reviews"
    / "g5-v05-localization-result-review-2026-12-25.md"
)

FROZEN_VALUES = (
    "G5_V05_ONE_SHOT_COMPLETED_NO_ELIGIBLE_FINAL_TOKEN_CANDIDATE_CELL",
    "NO_RETRY",
    "pythia410m-g5-localization-20261225-v0.5",
    "g5-scientific-cd9be85b-b3e1-47f0-955f-ab5dc7cbeb9a",
    "413fe3bafa566fe067ba6293dcc7a37de6be0560e5ccff370cf84f1706a0795e",
    "2f27a129d60db48070fc1a31db0d842d3b6cd7d88d659de6a9f24a2b7f17c189",
    "434443fa16031c88b3856a9bfe387da6404c3a47f7b232323fda907448c1939d",
    "d1ebef20aa88488311a953030bd3cac180b9eda9240a8a0e72427e2a439e44c5",
    "e33b0816996fd36e3c39e2d9d532b10e306a77d2",
    "8dacd4b9c96ff9750c172622a1585e20755ed347",
    "candidate_final_token_cell_count = 0",
    "scientific_candidate_found = false",
    "retry_under_same_protocol_authorized = false",
)

CELL_IDS = (
    "fixed-gap-12__layer04-to16",
    "fixed-gap-12__layer06-to18",
    "fixed-gap-12__layer08-to20",
    "fixed-gap-12__layer10-to22",
    "fixed-target-24__layer08-to24",
    "fixed-target-24__layer10-to24",
    "fixed-target-24__layer14-to24",
    "fixed-target-24__layer16-to24",
    "observer-ablation__layer12-penultimate-to24-final",
)


def test_g5_v05_result_review_pins_completed_null_result() -> None:
    text = REVIEW_PATH.read_text(encoding="utf-8")
    for value in FROZEN_VALUES:
        assert value in text
    for cell_id in CELL_IDS:
        assert cell_id in text
    assert "candidate_fixed_map_neighbor" not in text
    assert "control_equivalent_neighbor" in text
    assert "partial_or_heterogeneous_neighbor" in text
    assert "Every cell failed `predictive_gate_passed`" in text
    assert "producer provenance schema does not emit `consumer_binding_sha256`" in text
