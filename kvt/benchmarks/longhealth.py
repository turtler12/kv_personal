"""LongHealth (Adams et al., 2024): 5-option clinical MC questions over long patient records.

Source: the `HaimingW/ptb-longhealth` HF mirror (test split, 400 rows = 20 fictional patients x 20 questions),
pinned by commit. Each row's `question` field is ONE prompt string: an instruction, the patient's full
clinical record ("=== Clinical Documents === ... --- Text 0 --- ..."; ~38-51k chars, ~10-13k tokens) and a
final "Question: ..." line; the options are separate columns A-E with the letter answer in `answer`.

We split the prompt at its LAST "\\n\\nQuestion: " into the prefill span (instruction + patient record,
identical for all 20 questions of a patient -> amortized prefill, `group_key="patient_id"`) and the
per-question tail. Answer distribution (A/B/C/D/E = 57/103/120/74/46) is uneven, so the majority-class
baseline (.30) sits above the 1/5 chance floor.

``longhealth`` (all 400) is the old eval. The canonical eval from 2026-10-14 is ``longhealth_test``: a fixed
PATIENT split (no native split exists) -- patients ordered by sha256("longhealth-split-v1\\0" + patient_id); the first 8
are TRAIN (task-specific training, kvt/taskdata.py), the next 2 VAL, the last 10 TEST (``longhealth_test`` = their 200
questions; same rows/ids/selection namespace as ``longhealth``, filtered to the test patients).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import dataclasses
import hashlib
import re

from .spec import BENCHMARKS, mc_benchmark, register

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


SPLIT_SALT = "longhealth-split-v1"
N_TRAIN, N_VAL, N_TEST = 8, 2, 10


def patient_split(patient_ids) -> dict[str, list[str]]:
    """Deterministic patient split: order by sha256(SPLIT_SALT + NUL + patient_id); first 8 train, next 2 val, last 10
    test (each list in that hash order)."""
    order = sorted(set(patient_ids), key=lambda p: hashlib.sha256(f"{SPLIT_SALT}\0{p}".encode()).hexdigest())
    if len(order) != N_TRAIN + N_VAL + N_TEST:
        raise ValueError(f"LongHealth split expects {N_TRAIN + N_VAL + N_TEST} patients, got {len(order)}")
    return {"train": order[:N_TRAIN], "val": order[N_TRAIN:N_TRAIN + N_VAL], "test": order[N_TRAIN + N_VAL:]}


def split_records(split: str) -> list[dict[str, Any]]:
    """The records (all questions) of one patient split: "train" | "val" | "test"."""
    recs = _records()
    keep = set(patient_split(str(r["patient_id"]) for r in recs)[split])
    return [r for r in recs if str(r["patient_id"]) in keep]


def _context(m: Mapping[str, Any]) -> str:
    return str(m["context_text"])


def _tail(m: Mapping[str, Any]) -> str:
    return f"Question: {m['question_text']}\nAnswer:"


def normalise_record(text: str) -> str:
    """Formatting-normalised record (diagnostic): collapse space runs, drop rule-only lines, strip '**'.
    Every word and number is kept; only layout characters change."""
    out = []
    for line in text.split("\n"):
        if re.fullmatch(r"\s*[-=]{3,}[\s\-=]*", line):
            continue
        out.append(re.sub(r" {2,}", " ", line.replace("**", "")).rstrip())
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out))


def split_instruction(context: str) -> tuple[str, str]:
    """(instruction header, record from 'Patient:' on) of a LongHealth prefill span."""
    i = context.find("Patient:")
    if i <= 0:
        raise ValueError("LongHealth context without a 'Patient:' line")
    return context[:i], context[i:]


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


# Canonical eval (2026-10-14): the 10 TEST patients' 200 questions. Same spec as ``longhealth`` (same selection
# namespace -> same exact ids and within-patient order), records filtered to the test patients.
register(dataclasses.replace(BENCHMARKS["longhealth"], name="longhealth_test",
                             load_records=lambda: split_records("test")))


# ---- diagnostic variants (same rows / ids / namespace; ONE change each) ----
# longhealth_plain: formatting-normalised record (layout only; every word and number kept).
register(dataclasses.replace(BENCHMARKS["longhealth"], name="longhealth_plain",
                             build_context=lambda m: normalise_record(_context(m))))
# longhealth_rec: the instruction header moves from the transferred context to the tail (B reads it natively).
register(dataclasses.replace(BENCHMARKS["longhealth"], name="longhealth_rec",
                             build_context=lambda m: split_instruction(_context(m))[1],
                             build_tail=lambda m: split_instruction(_context(m))[0] + _tail(m)))
