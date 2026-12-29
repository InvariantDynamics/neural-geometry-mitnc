from __future__ import annotations

from pathlib import Path

from neural_geometry.prompt_set_behavior import expected_behavior_label, summarize_hits, token_hit_rank
from neural_geometry.prompt_sets import load_prompt_set


def test_expected_behavior_label_reads_operation_expected_label() -> None:
    prompt_set = load_prompt_set(Path.cwd(), "months_offset_addition_multitemplate_choices_v0")

    assert expected_behavior_label(prompt_set, 0) == "January"
    assert expected_behavior_label(prompt_set, 4) == "February"


def test_token_hit_rank_normalizes_surface_punctuation() -> None:
    assert token_hit_rank([" therefore", " January,"], "January") == 2
    assert token_hit_rank([" Jan", " February"], "January") is None


def test_summarize_hits_reports_topk_rates() -> None:
    summary = summarize_hits([1, 4, None], 3)

    assert summary["top1_hit_rate"] == 1 / 3
    assert summary["top5_hit_rate"] == 2 / 3
    assert summary["topk_hit_rate"] == 2 / 3
    assert summary["mean_hit_rank"] == 2.5
