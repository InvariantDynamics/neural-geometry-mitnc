from __future__ import annotations

from pathlib import Path

REVIEW_PATH = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "reviews"
    / "inkling2-mini-g4-g5-v2-result-review-2026-12-26.md"
)

FROZEN_VALUES = (
    "INKLING2_MINI_G4_G5_V2_ONE_SHOT_CONFIRMATORY_PASS_NINE_OF_NINE_LOCALIZATION_CELLS",
    "NO_RETRY",
    "pythia410m-inkling2-mini-localization-20261226-v2",
    "inkling2-experiment-041b3531-31e3-49d5-b4bc-2ce80da84916",
    "ed52c58e12aedf31c23abb97ca111acf60d41c38ffe20b50a905d36c09b47954",
    "55d9e49d88ce74972da21610b50423e1fa3b14234de4d4910400e2bc5d0ba150",
    "9ecfbbdb6a01890293147512cc2090812b8e3d6c4ba97499a141889bb0c16e0f",
    "25ab79fbe03f6050aa41ad268fe159aa0f4bd58003780f079e7cb3cd657b8123",
    "0449b1eb34b9f79e7ce0ee1b1e1cb226ffab1562ed86b93a2601fc589539968b",
    "0.392484",
    "0.000999",
    "0.001998",
    "0.524003",
    "candidate_fixed_map_neighbor",
    "8fa4fe435efc3951020c6896edaebd24dd1d4d0bf579c4d6aa20372647ed442e",
    "f94074211daf2b27303c8fc072075b692fb48e13bdfbea7e4ac43aff678375c5",
    "eb4ef1b07b6b7c1de1ac3c53e7ed6b74523501ae4324826415328dc0598b9cd6",
    "6a3e4c03c0c4fee2bb495affbd9fb6a146267e5e1d3ed290f70e27d14fb942f6",
    "832f1d76e68787011bf71bc2fc204ef5330e2b609a3034c9e7a5bcb64a4abe4d",
    "7d72b60e123e942edab9c62ef36e0bb29cfca846a74854d0542f8b4c853068ca",
)


def test_inkling2_v2_result_review_pins_frozen_result() -> None:
    text = REVIEW_PATH.read_text(encoding="utf-8")
    for value in FROZEN_VALUES:
        assert value in text
    assert text.count("| `fixed-gap-24__visit") == 4
    assert text.count("| `fixed-target-48__visit") == 4
    assert "| `observer-ablation__visit24-penultimate-to48-final` |" in text
    assert "The deterministic replay verifier accepts this package exactly (`valid: true`, exit status `0`)" in text
    assert "leaves the four sealed `letters` replication groups sealed" in text
