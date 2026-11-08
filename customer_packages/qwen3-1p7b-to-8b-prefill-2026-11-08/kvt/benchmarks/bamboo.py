"""BAMBOO PaperQA / MeetingQA (Dong et al., LREC-COLING 2024): human-written 4-option questions
over real NLP papers and parliamentary committee meeting transcripts.

Registered as `bamboo_{paperqa,meetingqa}_{16k,4k}`. The 16k files hold 4k-16k-token documents
(~7.5k mean), the 4k files <=4k tokens, so the pair gives a clean context-length comparison
inside the 32k window. Each document carries 3-5 questions, so the context prefill is
amortized across them (`group_key="content"`).

Source: not on the HF Hub -- raw JSONL from the BAMBOO GitHub repo, pinned by commit and cached
under $HF_HOME/kvt-raw/. The files need cleaning (verified at the revision below):
  - a few lines aren't strict JSON (raw tabs -> parsed with strict=False; one paperqa_16k line
    has unescaped quotes and is skipped);
  - some rows have malformed option lists (1-7 entries) or answers like "" / "B,".
We keep rows with exactly 4 options and a single A-D answer:
  paperqa_16k 84 rows/22 papers, meetingqa_16k 88/30, paperqa_4k 74/25, meetingqa_4k 85/30.
They are small, so `--examples` above that just uses every row (CIs will be wide).
"""

from __future__ import annotations

import json
import os
import re
import urllib.request
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from typing import Any

from ..artifacts import read_text_robust
from .spec import mc_benchmark, register

_REV = "f230f206148396c12774ef3a632df291d96dc6ab"
_BASE = f"https://raw.githubusercontent.com/RUCAIBox/BAMBOO/{_REV}/datasets"
_LETTER = re.compile(r"^\s*[A-D]\s*[.)]\s*")


def _download(fname: str) -> Path:
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    path = root / "kvt-raw" / "bamboo" / _REV / fname
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"{_BASE}/{fname}", timeout=60) as resp:
            data = resp.read()
        tmp = path.with_name(path.name + ".part")
        tmp.write_bytes(data)
        os.replace(tmp, path)
    return path


def parse_records(text: str) -> list[dict[str, Any]]:
    """Lenient JSONL parse + filter to clean 4-option, single-answer rows."""

    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            raw = json.loads(line, strict=False)
        except json.JSONDecodeError:
            continue  # unrecoverable line (unescaped quotes); skipped deterministically
        answer = str(raw.get("answer", "")).strip()
        options = raw.get("options") or []
        if len(answer) != 1 or answer not in "ABCD" or len(options) != 4:
            continue
        rows.append({
            "content": raw["content"],
            "question": raw["question"],
            "options": [_LETTER.sub("", str(o)).strip() for o in options],
            "label": "ABCD".index(answer),
        })
    return rows


def _records(fname: str) -> list[dict[str, Any]]:
    return parse_records(read_text_robust(_download(fname)))


def _context(m: Mapping[str, Any], *, kind: str) -> str:
    return f"{kind}:\n{m['content'].strip()}\n\n"


def _tail(m: Mapping[str, Any]) -> str:
    return f"Question: {m['question']}\nAnswer:"


for _task, _kind in (("paperqa", "Paper"), ("meetingqa", "Meeting transcript")):
    for _length in ("16k", "4k"):
        register(mc_benchmark(
            f"bamboo_{_task}_{_length}",
            dataset_id="RUCAIBox/BAMBOO",
            revision=_REV,
            split=f"{_task}_{_length}",
            question_key="question",
            choices=lambda m: [" " + o for o in m["options"]],
            label="label",
            context=partial(_context, kind=_kind),
            tail=_tail,
            load_records=partial(_records, f"{_task}_{_length}.jsonl"),
            group_key="content",
            metadata_keys=("content", "question", "options", "label"),
            num_choices=4,
            examples=500,
        ))
