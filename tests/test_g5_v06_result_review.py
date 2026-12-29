from __future__ import annotations

from pathlib import Path

REVIEW_PATH = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "reviews"
    / "g5-v06-localization-result-review-2026-12-25.md"
)

FROZEN_VALUES = (
    "G5_V06_ONE_SHOT_COMPLETED_SEVEN_OF_NINE_CANDIDATE_FIXED_MAP_NEIGHBOR_CELLS",
    "NO_RETRY",
    "pythia410m-g5-localization-20261225-v0.6",
    "g5-scientific-794b42f1-74ec-4ad8-8a91-abc6fe765f03",
    "0d8e4888479a97d864d405094a6bea1070722db7d8053702930bbff6f0d2de30",
    "a9139e12664119dff527bdacc6fc2b19afdb64280242ab049b12c8c15c5d8eb9",
    "0406b6ebe3901424a3912e1b8eee19e6e03adf263ed9d75e64cafb96519a1468",
    "dc99ddfb89532675049cb08e6ed8e71c29272a6913dd268bd2410b3872bdf48a",
    "c90fb5cd99bc5ae2c3ed468f5f04b60655f1240105cbaef1d550723616a099b8",
    "5b8f2ef72ae160047b09bf44e01d3b948cbb0571dd40a7381f6c87ade6d4ce27",
    "24da0f454d8c9c4263ae691d342c138681c5a1c9",
    "3ad0bb1f8c182b0d5a56ef9540fc78da157d15af",
    "b9bbd4cb4550ef049775c021af87b11d9c9e753562d815a352efe6e2094341d3",
    "53f66fc250d3fa90574d816554fb271d449c3e97286b0203fe4fc58669805d4f",
    "candidate_final_token_cell_count = 7",
    "scientific_candidate_found = true",
    "retry_under_same_protocol_authorized = false",
    '"candidate_fixed_map_neighbor": 7',
    '"predictive_only_neighbor": 1',
    '"partial_or_heterogeneous_neighbor": 1',
    'metric_names = ["PSE_v1", "Spearman_fidelity", "LGD_v1", "neighbor_edge_recall"]',
    "zero `LGD == PSE` rows",
    "role-keyed `PACKAGE_ARTIFACT_ROLES`",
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


def test_g5_v06_result_review_pins_completed_candidate_result() -> None:
    text = REVIEW_PATH.read_text(encoding="utf-8")
    for value in FROZEN_VALUES:
        assert value in text
    for cell_id in CELL_IDS:
        assert cell_id in text
    assert "The process exited with status `0`" in text
    assert "four sealed `letters` replication groups remain sealed" in text
    assert "G5 v0.6 scientific artifact binding failed" in text
    assert "Exit status was `0`" in text
