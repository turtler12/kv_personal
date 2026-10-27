from __future__ import annotations

import pytest

from kvt.audio_distill_eval import extract_mcq


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("The correct answer is: **B. Quantitative.**\nExplanation", "B"),
        ("The correct answer is **A. India**.", "A"),
        ("Option (D) is best.", "D"),
        ("(C)", "C"),
        ("The analysis is statistical", None),
        ("work is 100 J", None),
    ],
)
def test_extract_mcq_from_verbose_qwen_outputs(text: str, expected: str | None) -> None:
    assert extract_mcq(text, []) == expected


def test_extract_mcq_respects_declared_choice_count() -> None:
    assert extract_mcq("The answer is D.", ["one", "two", "three"]) is None
