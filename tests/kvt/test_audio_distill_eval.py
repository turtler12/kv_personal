from __future__ import annotations

import pytest

from kvt.audio_distill_eval import _set_adapter_enabled, extract_mcq, parse_args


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


def test_adapter_task_gate_restores_original_scaling() -> None:
    class Adapter:
        lora_A = object()
        lora_B = object()
        scaling = 2.0

    adapter = Adapter()

    class Model:
        def modules(self):
            return [adapter]

    _set_adapter_enabled(Model(), False)
    assert adapter.scaling == 0.0
    _set_adapter_enabled(Model(), True)
    assert adapter.scaling == 2.0


def test_parse_task_specific_generation_limits() -> None:
    args = parse_args(
        [
            "--teacher-jsonl",
            "teacher.jsonl",
            "--output-jsonl",
            "predictions.jsonl",
            "--summary-json",
            "summary.json",
            "--max-new-tokens",
            "64",
            "--mcq-max-new-tokens",
            "8",
        ]
    )
    assert args.max_new_tokens == 64
    assert args.mcq_max_new_tokens == 8
