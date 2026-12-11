"""LongBench v2 (Bai et al., 2024; THUDM/LongBench-v2): 503 hard 4-option multiple-choice questions over long real
documents across 6 task families (single-/multi-document QA, long in-context learning, long-dialogue history, code
repositories, long structured data). Human experts score 53.7% (15-minute limit); chance 25%.

Registered as ``longbench2_28k``: only the questions whose prefill span is <= MAX_CONTEXT_TOKENS Qwen3 tokens (no
context is ever truncated inside the 32k window; the same cap as FinDVer). At revision 2b48e494 that keeps 97 of 503
questions over 96 documents (one question per document but one), over 11 sub-domains (Academic 32, Legal 17,
Multi-news 12, Governmental 11, ...; answers A/B/C/D = 16/21/34/26, so the majority baseline is .35); most of the documents
are 16k-28k tokens, a range none of the other long-QA evals covers. The whole kept set is the eval (no subsampling).

Framed like QuALITY: the document is the prefill span ("Document:" header), the question the per-question tail;
options are the dataset's choice_A..D (lettered by ``with_letter_options``), label = the answer letter.

Source: the Hub repo's single ``data.json`` at a pinned commit, downloaded once to
``$HF_HOME/kvt-raw/longbench2/<rev>/data.json`` (465 MB; contexts included).
"""

from __future__ import annotations

import hashlib
import json
import os
import urllib.request
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

from ..artifacts import read_text_robust
from .spec import mc_benchmark, register

_REV = "2b48e494f2c7a2f0af81aae178e05c7e1dde0fe9"
_URL = f"https://huggingface.co/datasets/THUDM/LongBench-v2/resolve/{_REV}/data.json"
MAX_CONTEXT_TOKENS = 28_000
_MAX_CHARS_TO_TOKENIZE = MAX_CONTEXT_TOKENS * 8  # longer contexts cannot fit (>= ~2 chars/token): skip tokenizing them
_LETTERS = "ABCD"


def raw_dir() -> Path:
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return root / "kvt-raw" / "longbench2" / _REV


def _download() -> Path:
    path = raw_dir() / "data.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".part")
        with urllib.request.urlopen(_URL, timeout=1200) as resp, open(tmp, "wb") as f:
            while chunk := resp.read(1 << 24):
                f.write(chunk)
        os.replace(tmp, path)
    return path


@lru_cache(maxsize=1)
def items() -> list[dict[str, Any]]:
    return json.loads(read_text_robust(_download()))


def _context(m: Mapping[str, Any]) -> str:
    """Prefill span: the whole document."""
    return f"Document:\n{m['context'].strip()}\n\n"


def _tail(m: Mapping[str, Any]) -> str:
    return f"Question: {m['question'].strip()}\nAnswer:"


@lru_cache(maxsize=1)
def prefill_tokens() -> dict[str, int]:
    """Qwen3 (1.7B tokenizer) token count of each item's prefill span (-1 = too long to fit, not tokenized); cached
    next to the raw file."""
    from ..registry import load_tokenizer, resolve

    cache = raw_dir() / f"prefill_tokens-{resolve('1.7B').revision[:12]}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    tok = load_tokenizer("1.7B")
    out = {x["_id"]: (len(tok.encode(_context(x), add_special_tokens=False))
                      if len(x["context"]) <= _MAX_CHARS_TO_TOKENIZE else -1) for x in items()}
    tmp = cache.with_name(cache.name + ".part")
    tmp.write_text(json.dumps(out, sort_keys=True))
    os.replace(tmp, cache)
    return out


def record(x: Mapping[str, Any]) -> dict[str, Any]:
    """One raw LongBench v2 item -> the benchmark record (also used for task-training items, kvt/taskdata.py)."""
    return {"id": x["_id"], "question": x["question"], "context": x["context"],
            "doc": hashlib.sha256(x["context"].encode()).hexdigest()[:16],
            "domain": x["domain"], "sub_domain": x["sub_domain"], "difficulty": x["difficulty"],
            "options": [x[f"choice_{c}"] for c in _LETTERS], "label": _LETTERS.index(x["answer"])}


def _records() -> list[dict[str, Any]]:
    toks = prefill_tokens()
    return [record(x) for x in sorted(items(), key=lambda x: x["_id"]) if 0 <= toks[x["_id"]] <= MAX_CONTEXT_TOKENS]


register(mc_benchmark(
    "longbench2_28k",
    dataset_id="THUDM/LongBench-v2",
    revision=_REV,
    split="train",
    question_key="question",
    id_key="id",
    choices=lambda m: [" " + str(o).strip() for o in m["options"]],
    label="label",
    context=_context,
    tail=_tail,
    load_records=_records,
    group_key="doc",                  # a few documents carry several questions -> one prefill each
    metadata_keys=("id", "question", "context", "doc", "domain", "sub_domain", "difficulty", "options", "label"),
    num_choices=4,
    examples=500,
))
