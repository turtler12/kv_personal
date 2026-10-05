"""ARC (AI2 Reasoning Challenge): grade-school science MC-QA. ~4 options, chance ~0.25.

answerKey is a letter; map it to the option index via choices.label. QA-style prompt.
"""

from __future__ import annotations

from .spec import mc_benchmark, register

_REV = "210d026faf9955653af8916fad021475a3f00453"


def _choices(m: dict) -> list[str]:
    return [" " + str(t) for t in m["choices"]["text"]]


def _label(m: dict) -> int:
    return list(m["choices"]["label"]).index(m["answerKey"])


register(mc_benchmark(
    "arc_challenge", dataset_id="allenai/ai2_arc", revision=_REV, hf_name="ARC-Challenge",
    split="test", question_key="question", id_key="id",
    choices=_choices, label=_label, metadata_keys=("choices", "answerKey"),
    prompt_template="Question: {text}\nAnswer:",
))

register(mc_benchmark(
    "arc_easy", dataset_id="allenai/ai2_arc", revision=_REV, hf_name="ARC-Easy",
    split="test", question_key="question", id_key="id",
    choices=_choices, label=_label, metadata_keys=("choices", "answerKey"),
    prompt_template="Question: {text}\nAnswer:",
))
