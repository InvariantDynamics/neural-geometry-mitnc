"""Shared sentinel prompts for payload-free reference-capture checks.

SPDX-License-Identifier: LicenseRef-MITNC-1.1
Rights-Reserved: TDM reserved under EU 2019/790 Art. 4(3), subject to LICENSE
"""

from __future__ import annotations

SENTINEL_PROMPTS = [
    {
        "sentinel_id": "ascii_pangram",
        "text_utf8": "The quick brown fox jumps over the lazy dog.",
    },
    {
        "sentinel_id": "ordered_letters",
        "text_utf8": "A B C D E F G H",
    },
    {
        "sentinel_id": "ordered_digits",
        "text_utf8": "0 1 2 3 4 5 6 7 8 9",
    },
    {
        "sentinel_id": "punctuation",
        "text_utf8": "red, green, blue; circle, square, triangle.",
    },
    {
        "sentinel_id": "calendar_sentence",
        "text_utf8": "January follows December in a repeating calendar cycle.",
    },
    {
        "sentinel_id": "two_lines",
        "text_utf8": "A short sentence.\nA second line.",
    },
    {
        "sentinel_id": "leading_space",
        "text_utf8": " leading space preserved",
    },
    {
        "sentinel_id": "tab_separated",
        "text_utf8": "Tabs\tseparate\tfields.",
    },
]
