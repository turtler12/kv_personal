"""LongHealth (Adams et al., 2024): 5-option clinical MC questions over long patient records.

Source: the `HaimingW/ptb-longhealth` HF mirror (test split, 400 rows = 20 fictional patients x 20 questions),
pinned by commit. Each row's `question` field is ONE prompt string: an instruction, the patient's full
clinical record ("=== Clinical Documents === ... --- Text 0 --- ..."; ~38-51k chars, ~10-13k tokens) and a
final "Question: ..." line; the options are separate columns A-E with the letter answer in `answer`.

We split the prompt at its LAST "\\n\\nQuestion: " into the prefill span (instruction + patient record,
identical for all 20 questions of a patient -> amortized prefill, `group_key="patient_id"`) and the
per-question tail. Answer distribution (A/B/C/D/E = 57/103/120/74/46) is uneven, so the majority-class
baseline (.30) sits above the 1/5 chance floor.

Every patient is evaluated, so there are no non-eval documents for eval-matched training.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from .spec import mc_benchmark, register

_REV = "87527ac6372ddb8b83df4b6bd697bc3fee406ee8"
_URL = f"https://huggingface.co/datasets/HaimingW/ptb-longhealth/resolve/{_REV}/data/test-00000-of-00001.parquet"
_SPLIT_AT = "\n\nQuestion: "
_LETTERS = "ABCDE"


def split_prompt(prompt: str) -> tuple[str, str]:
    """(patient-record prefill span, question text) from one LongHealth prompt string."""
    head, sep, question = prompt.rpartition(_SPLIT_AT)
    if not sep or not head:
        raise ValueError("LongHealth prompt without a final 'Question:' line")
    return head + "\n\n", question.strip()


def _records() -> Any:
    from datasets import load_dataset  # lazy

    rows = load_dataset("parquet", data_files={"test": _URL}, split="test")
    out, ctx_of = [], {}
    for r in rows:
        context, question = split_prompt(str(r["question"]))
        pid = str(r["patient_id"])
        if ctx_of.setdefault(pid, context) != context:
            raise ValueError(f"LongHealth {pid}: questions do not share one patient record")
        out.append({**r, "context_text": context, "question_text": question,
                    "uid": f"{pid}-q{int(r['question_no']):02d}"})
    return out


def _context(m: Mapping[str, Any]) -> str:
    return str(m["context_text"])


def _tail(m: Mapping[str, Any]) -> str:
    return f"Question: {m['question_text']}\nAnswer:"


register(mc_benchmark(
    "longhealth",
    dataset_id="HaimingW/ptb-longhealth",
    revision=_REV,
    split="test",
    question_key="question_text",
    id_key="uid",
    choices=lambda m: [" " + str(m[c]) for c in _LETTERS],
    label=lambda m: _LETTERS.index(str(m["answer"]).strip()),
    context=_context,
    tail=_tail,
    load_records=_records,
    group_key="patient_id",          # one prefill per patient record serves its 20 questions
    metadata_keys=("context_text", "question_text", "patient_id", "question_no", "answer", *_LETTERS),
    num_choices=5,
    examples=500,
))
