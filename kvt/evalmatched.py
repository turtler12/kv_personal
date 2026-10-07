"""Eval-matched calibration corpus for the long-context QA benchmarks (an explicit, opt-in experiment).

Default mapper fits use FineWeb only. This corpus answers a different question: does fitting the map on
text from the SAME distribution as the long-QA evals help? It holds the prefill spans (exactly the
benchmark's ``context`` text, e.g. "Contract:\\n<premise>\\n\\n") of documents that the evals can never
see:

  - QuALITY: the ``train`` split articles (the eval uses ``validation``; QuALITY splits are article-disjoint),
  - ContractNLI: the ``contractnli_b`` ``train`` split contracts (the eval uses ``test``),
  - BAMBOO PaperQA: the ``paperqa_4k`` papers (the eval uses ``paperqa_16k``; there is no train split).

Every candidate is also checked against EVERY document of the eval splits (normalised-prefix hash), so the
test documents are exactly the original eval documents and none of them is in the corpus. Per-source caps
match the eval-row mix (see CAP). Built once to
``$HF_HOME/kvt-raw/evalmatched/longqa-v1.jsonl`` (rows: id, source, text); the file's sha256 is the
DatasetPin revision so a changed corpus changes every store key.

Build:  python -m kvt.evalmatched   (prints per-source counts; idempotent)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from .registry import DatasetPin

DATASET_ID = "kvt-evalmatched/longqa-v1"
SPLIT = "train"


def corpus_path() -> Path:
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return root / "kvt-raw" / "evalmatched" / "longqa-v1.jsonl"


def _norm_key(text: str) -> str:
    """Overlap key: first 2000 non-space chars of the document body, lowercased."""
    body = re.sub(r"\s+", "", text)[:2000].lower()
    return hashlib.sha256(body.encode()).hexdigest()


def _quality_docs() -> tuple[list[tuple[str, str, str]], set[str]]:
    from datasets import load_dataset

    from .benchmarks.quality import _REV, _context

    out, seen = [], set()
    for row in load_dataset("tasksource/QuALITY", split="train", revision=_REV):
        aid = str(row["article_id"])
        if aid in seen:
            continue
        seen.add(aid)
        out.append((f"quality-{aid}", "quality", _context(row)))
    test = {_norm_key(str(r["article"])) for r in load_dataset("tasksource/QuALITY", split="validation", revision=_REV)}
    return out, test


def _contractnli_docs() -> tuple[list[tuple[str, str, str]], set[str]]:
    from datasets import load_dataset

    from .benchmarks.contractnli import _REV, _context, _records

    url = (f"https://huggingface.co/datasets/kiddothe2b/contract-nli/resolve/{_REV}/"
           "contractnli_b/train/0000.parquet")
    out, seen = [], set()
    for row in load_dataset("parquet", data_files={"train": url}, split="train"):
        key = hashlib.sha256(str(row["premise"]).encode()).hexdigest()[:16]
        if key in seen:
            continue
        seen.add(key)
        out.append((f"contractnli-{key}", "contractnli", _context(row)))
    test = {_norm_key(str(r["premise"])) for r in _records()}
    return out, test


def _bamboo_docs() -> tuple[list[tuple[str, str, str]], set[str]]:
    from .benchmarks.bamboo import _context, _records

    out, seen = [], set()
    for row in _records("paperqa_4k.jsonl"):
        key = hashlib.sha256(str(row["content"]).encode()).hexdigest()[:16]
        if key in seen:
            continue
        seen.add(key)
        out.append((f"bamboo-{key}", "bamboo_paperqa", _context(row, kind="Paper")))
    test = {_norm_key(str(r["content"])) for r in _records("paperqa_16k.jsonl")}
    return out, test


def _body(source: str, text: str) -> str:
    """Strip the benchmark's context header so overlap keys compare document bodies."""
    for head in ("Contract:\n", "Paper:\n"):
        if text.startswith(head):
            return text[len(head):]
    return text


# Per-source cap so the corpus mix matches the eval-row mix (long-QA evals: 500 QuALITY / 500 ContractNLI /
# 84 BAMBOO rows = 46/46/8%): QuALITY train has 150 articles, ContractNLI train 422 contracts -> keep 150
# (sorted by id, deterministic), BAMBOO paperqa_4k 25 papers -> 150/150/25 docs.
CAP = {"quality": 150, "contractnli": 150, "bamboo_paperqa": 150}


def build(force: bool = False) -> Path:
    path = corpus_path()
    if path.exists() and not force:
        return path
    rows: list[dict[str, Any]] = []
    for fn in (_quality_docs, _contractnli_docs, _bamboo_docs):
        docs, test_keys = fn()
        kept = dropped = 0
        for doc_id, source, text in sorted(docs):
            if kept >= CAP[source]:
                break
            if _norm_key(_body(source, text)) in test_keys:
                dropped += 1
                continue
            rows.append({"id": doc_id, "source": source, "text": text})
            kept += 1
        print(f"[evalmatched] {fn.__name__[1:-5]}: kept {kept} docs, dropped {dropped} overlapping an eval document", flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)
    return path


def records() -> list[dict[str, Any]]:
    path = corpus_path()
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: build it first with `python -m kvt.evalmatched`")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def pin() -> DatasetPin:
    """DatasetPin for the corpus; revision = file sha256 (or 'unbuilt' before the build)."""
    path = corpus_path()
    rev = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "unbuilt"
    return DatasetPin(dataset_id=DATASET_ID, name=None, split=SPLIT, revision=rev, text_key="text", id_key="id")


def is_evalmatched(dataset: DatasetPin) -> bool:
    return dataset.dataset_id == DATASET_ID


if __name__ == "__main__":
    p = build(force=bool(os.environ.get("KVT_EVALMATCHED_FORCE")))
    rs = records()
    from collections import Counter

    print(f"[evalmatched] {p}: {len(rs)} docs {dict(Counter(r['source'] for r in rs))}", flush=True)
    os._exit(0)  # HF streaming/download threads can hang interpreter exit
