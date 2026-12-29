from __future__ import annotations

from pathlib import Path

REVIEW_PATH = (
    Path(__file__).resolve().parents[1]
    / "docs"
    / "reviews"
    / "inkling2-mini-g4-g5-result-review-2026-12-26.md"
)

FROZEN_VALUES = (
    "INKLING2_MINI_G4_G5_ONE_SHOT_CONFIRMATORY_PASS_NINE_OF_NINE_LOCALIZATION_CELLS",
    "NO_RETRY",
    "pythia410m-inkling2-mini-localization-20261226-v1",
    "inkling2-experiment-a490c9cb-62cb-4030-b93c-234652f97053",
    "8b5b13bad11384c00a89743797e0a58bfd18a865ccebcf62bb21330d598f8691",
    "c864b35baf7f7297e4d1df1f58585ab54d41c2e3ab7ca9a9da36594de42b268a",
    "9ecfbbdb6a01890293147512cc2090812b8e3d6c4ba97499a141889bb0c16e0f",
    "72b62013744561f3f7afd1191eb8d59add6f0b9721b94178766ee61f7832bd17",
    "1594ba838900891f2fbbb9d71519e9a094209e5afd97c229ed6eaf8c8809abb3",
    "c61333799825ddb9d2246d829276c182cd724b9bf0b4b05bc9aec715b0159582",
    "Inkling-2-Mini-oQ4e-mtp",
    "16,873,811,514",
    "0.392484",
    "0.000999",
    "0.001998",
    "0.13786213786213786",
    "0.5446662789424171",
    "nine of nine frozen localization cells",
    "candidate_fixed_map_neighbor",
    "eb4ef1b07b6b7c1de1ac3c53e7ed6b74523501ae4324826415328dc0598b9cd6",
    "6a3e4c03c0c4fee2bb495affbd9fb6a146267e5e1d3ed290f70e27d14fb942f6",
    "3d4a950774201eb8e2594242f5975924a27934729aed291305500393e10f81d9",
)

PACKAGE_HASHES = (
    "b3de4baf8ccdb18d3ecbb863617a38dcc54733dc03a134996ed8826d730a0c5a",
    "f94074211daf2b27303c8fc072075b692fb48e13bdfbea7e4ac43aff678375c5",
    "a56b94585dccc56f1911e94e5b0006ec2680107be67a29a049fc28b677e2740e",
    "6a3e4c03c0c4fee2bb495affbd9fb6a146267e5e1d3ed290f70e27d14fb942f6",
    "06f3ce9cbfc820d215904dd1434f93cbc3faf9f5ebe51e4eb982b90476424978",
    "05d2ffeb7b26208117409d9afd71ef68fed01900d5d0c4cf5559cf62f646a3ed",
)

CELL_IDS = (
    "fixed-gap-24__visit08-to32",
    "fixed-gap-24__visit12-to36",
    "fixed-gap-24__visit16-to40",
    "fixed-gap-24__visit20-to44",
    "fixed-target-48__visit16-to48",
    "fixed-target-48__visit20-to48",
    "fixed-target-48__visit28-to48",
    "fixed-target-48__visit32-to48",
    "observer-ablation__visit24-penultimate-to48-final",
)


def test_inkling2_result_review_pins_frozen_result_and_correction() -> None:
    text = REVIEW_PATH.read_text(encoding="utf-8")
    for value in FROZEN_VALUES:
        assert value in text
    for digest in PACKAGE_HASHES:
        assert digest in text
    for cell_id in CELL_IDS:
        assert cell_id in text
    assert "four `letters` groups remain sealed" in text
    assert "ValueError: Inkling2 G4 deterministic replay disagrees" in text
    assert "No prompt text, hidden states, logits, or weights were persisted" in text
