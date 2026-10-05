"""ARC (AI2 Reasoning Challenge) benchmark specs — allenai/ai2_arc.

Grade-school science multiple-choice QA. Each example has a `question`, `choices`
({text:[...], label:[A,B,...]}), and an `answerKey` (a letter). Scored like the other
benchmarks: prompt the question, score each option as a continuation by mean NLL, pick
the argmin; accuracy vs the gold answerKey. ~4 options so chance ~= 0.25.
- prompt template: "Question: {q}\nAnswer:" (QA-style, not completion)
- label: index of answerKey within choices.label (letters -> index)
"""

from __future__ import annotations

from .spec import BenchmarkSpec

_REV = "210d026faf9955653af8916fad021475a3f00453"


def _choices(m: dict) -> list[str]:
    return [" " + str(t) for t in m["choices"]["text"]]


def _label(m: dict) -> int:
    return list(m["choices"]["label"]).index(m["answerKey"])


ARC_CHALLENGE_SPEC = BenchmarkSpec(
    name="arc_challenge",
    dataset_id="allenai/ai2_arc",
    revision=_REV,
    split="test",
    text_key="question",
    id_key="id",
    hf_name="ARC-Challenge",
    metadata_keys=("choices", "answerKey"),
    label_key="answerKey",
    chance_floor=0.25,
    num_choices=4,
    default_examples=500,
    build_choices=_choices,
    namespace="qwen3-kv-transfer-arc_challenge-v1",
    prompt_template="Question: {text}\nAnswer:",
    build_label=_label,
)

ARC_EASY_SPEC = BenchmarkSpec(
    name="arc_easy",
    dataset_id="allenai/ai2_arc",
    revision=_REV,
    split="test",
    text_key="question",
    id_key="id",
    hf_name="ARC-Easy",
    metadata_keys=("choices", "answerKey"),
    label_key="answerKey",
    chance_floor=0.25,
    num_choices=4,
    default_examples=500,
    build_choices=_choices,
    namespace="qwen3-kv-transfer-arc_easy-v1",
    prompt_template="Question: {text}\nAnswer:",
    build_label=_label,
)
