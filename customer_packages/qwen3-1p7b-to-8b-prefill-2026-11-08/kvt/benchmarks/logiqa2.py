"""LogiQA 2.0 (Liu et al., IEEE/ACM TASLP 2023; the MRC part): 4-option logical-reasoning questions over a short
passage, translated from the Chinese Civil Service Entrance Examination (plus practice questions) by professional
translators. Splits (official ``MRC/{train,dev,test}.txt`` JSON lines): 12,567 / 1,569 / 1,572 questions; answers
0-3 (= A-D); every question has exactly 4 options.

Source: the Hub mirror ``datatune/LogiQA2.0`` of the official repo (github.com/csitfun/LogiQA2.0) at a pinned commit,
raw files downloaded once to ``$HF_HOME/kvt-raw/logiqa2/<rev[:12]>/MRC/<split>.txt``. License: the official repo
states CC BY-NC-SA 4.0; the mirror's card says MIT -- we treat it as CC BY-NC-SA 4.0 (research use only).

Registered (8B->32B suite, instructions/1014_8b32b_suite.md):

* ``logiqa2_test`` -- every test question (grouped by passage; a few passages carry 2-3 questions).
* ``logiqa2`` -- THE EVAL: 500 test passages x 1 question (``with_doc_sampling``: passages in the stable hash order of
  the selection namespace, the first question of each by selection key), so every item is an independent passage.
  Letters (``--option-format letters`` -> cache ``logiqa2_abcd``), its question-only floor ``logiqa2_qonly`` (passage
  replaced by the placeholder) and the thinking-on ``logiqa2_think`` (kvt/reason_benches.py; the same 500 rows/ids).

Framed like the long-QA benchmarks: the passage is the prefill span ("Passage:" header; A prefills it), the question
the per-question tail; options are lettered by ``with_letter_options``; label = the answer index.

Task-specific training pool (kvt/taskdata.py ``logiqa2``): the native TRAIN split minus every passage of the eval
(both kvt.taskdata.doc_keys) -- the official train split repeats ~200 test items verbatim.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import re
import urllib.request
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

from .spec import mc_benchmark, register, with_doc_sampling

DATASET_ID = "datatune/LogiQA2.0"
REV = "edbf6440d36a03f715c0c9d479f421f2ece87d6a"
SPLITS = ("train", "dev", "test")
EVAL_PASSAGES = 500
_LETTERS = "ABCD"


def raw_path(split: str) -> Path:
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return root / "kvt-raw" / "logiqa2" / REV[:12] / "MRC" / f"{split}.txt"


def _download(split: str) -> Path:
    path = raw_path(split)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = f"https://huggingface.co/datasets/{DATASET_ID}/resolve/{REV}/MRC/{split}.txt"
        with urllib.request.urlopen(url, timeout=600) as resp:
            data = resp.read()
        tmp = path.with_name(path.name + ".part")
        tmp.write_bytes(data)
        os.replace(tmp, path)
    return path


def passage_key(text: str) -> str:
    """Document id of a passage: whitespace-free, lower-cased text hash (the same passage under different spacing in
    two splits gets one id)."""
    return hashlib.sha256(re.sub(r"\s+", "", text).lower().encode()).hexdigest()[:16]


def record(x: Mapping[str, Any], split: str, line: int) -> dict[str, Any]:
    """One raw LogiQA 2.0 line -> the benchmark record. ``id`` = split + line number + the dataset's own id (the
    dataset ids are not unique within a split)."""
    if len(x["options"]) != 4 or int(x["answer"]) not in range(4):
        raise ValueError(f"logiqa2 {split}:{line}: expected 4 options and an answer in 0..3")
    return {"id": f"logiqa2-{split}-{line:05d}-{x['id']}", "passage": str(x["text"]).strip(),
            "question": str(x["question"]).strip(), "options": [str(o).strip() for o in x["options"]],
            "label": int(x["answer"]), "doc": passage_key(str(x["text"])),
            "types": "|".join(sorted(k for k, v in (x.get("type") or {}).items() if v))}


def parse_lines(text: str, split: str) -> list[dict[str, Any]]:
    return [record(json.loads(ln), split, i) for i, ln in enumerate(text.splitlines()) if ln.strip()]


@lru_cache(maxsize=None)
def records(split: str) -> tuple[dict[str, Any], ...]:
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}")
    return tuple(parse_lines(_download(split).read_text(encoding="utf-8"), split))


def _context(m: Mapping[str, Any]) -> str:
    """Prefill span: the passage."""
    return f"Passage:\n{m['passage']}\n\n"


def _tail(m: Mapping[str, Any]) -> str:
    return f"Question: {m['question']}\nAnswer:"


_BASE = register(mc_benchmark(
    "logiqa2_test",
    dataset_id=DATASET_ID,
    revision=REV,
    split="test",
    question_key="question",
    id_key="id",
    choices=lambda m: [" " + str(o).strip() for o in m["options"]],
    label="label",
    context=_context,
    tail=_tail,
    load_records=lambda: list(records("test")),
    group_key="doc",
    metadata_keys=("id", "passage", "question", "options", "label", "doc", "types"),
    num_choices=4,
    examples=2000,
))

# THE eval: 500 passages x 1 question (independent items), same selection namespace as logiqa2_test
EVAL = register(dataclasses.replace(with_doc_sampling(_BASE, EVAL_PASSAGES, 1), name="logiqa2"))


def _register_qonly() -> None:
    from .qonly import PLACEHOLDER

    register(dataclasses.replace(EVAL, name="logiqa2_qonly", build_context=lambda m: PLACEHOLDER))


_register_qonly()
