"""Eval-matched calibration corpora for the long-context QA benchmarks (an explicit, opt-in experiment).

Default mapper fits use FineWeb only. These corpora answer a different question: does fitting the map on
text from the SAME distribution as one eval help? One corpus PER BENCHMARK, so each benchmark's mapper is
fit only on that benchmark's own kind of document:

  - ``quality``      : QuALITY articles (train + validation splits),
  - ``contractnli``  : ContractNLI contracts (contractnli_b train + validation + test),
  - ``bamboo``       : BAMBOO PaperQA papers (paperqa_4k + paperqa_16k raw files, every parseable line).

Each corpus holds the prefill-span text (exactly the benchmark's ``context``, e.g. "Contract:\\n<premise>\\n\\n")
of every document of that benchmark EXCEPT the documents the eval actually scores (the 500 evaluated rows'
documents, recomputed with the same deterministic selection as the eval). Overlap is checked on a
normalised body prefix, so the test documents are exactly the original eval documents and none of them is in
the corpus. Built to ``$HF_HOME/kvt-raw/evalmatched/<name>-v1.jsonl`` (rows: id, source, text); the file's
sha256 is the DatasetPin revision, so a changed corpus changes every store key.

``longqa`` is the earlier MIXED corpus (150 QuALITY-train + 150 ContractNLI-train + 25 paperqa_4k, one
mapper for all three benchmarks); kept only so its recorded results stay reproducible.

Build:  python -m kvt.evalmatched [name ...]   (default: all per-benchmark corpora; idempotent)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

from .registry import DatasetPin

PREFIX = "kvt-evalmatched/"
SPLIT = "train"
EVAL_EXAMPLES = 500  # the long-QA evals score --examples 500 (BAMBOO has fewer rows -> all of them)
# corpus name -> the benchmark whose evaluated documents are excluded
BENCH = {"quality": "quality", "contractnli": "contractnli", "bamboo": "bamboo_paperqa_16k"}


def dataset_id(name: str) -> str:
    return f"{PREFIX}{name}-v1"


def corpus_path(name: str = "longqa") -> Path:
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return root / "kvt-raw" / "evalmatched" / f"{name}-v1.jsonl"


def _norm_key(text: str) -> str:
    """Overlap key: first 2000 non-space chars of the document body, lowercased."""
    body = re.sub(r"\s+", "", text)[:2000].lower()
    return hashlib.sha256(body.encode()).hexdigest()


def _body(text: str) -> str:
    """Strip the benchmark's context header so overlap keys compare document bodies."""
    for head in ("Contract:\n", "Paper:\n"):
        if text.startswith(head):
            return text[len(head):]
    return text


def eval_doc_keys(bench: str) -> set[str]:
    """Overlap keys of the documents the eval actually scores (same selection as the eval)."""
    from .benchmarks import get_specs, load_benchmark_rows
    from .benchmarks.spec import with_letter_options

    spec = with_letter_options(get_specs([bench])[0])
    return {_norm_key(_body(r.context or r.prompt)) for r in load_benchmark_rows(spec, examples=EVAL_EXAMPLES)}


# ---- candidate documents per benchmark: (doc_id, text) in the benchmark's prefill-span format ----

def _quality_candidates() -> list[tuple[str, str]]:
    from datasets import load_dataset

    from .benchmarks.quality import _REV, _context

    out, seen = [], set()
    for split in ("train", "validation"):
        for row in load_dataset("tasksource/QuALITY", split=split, revision=_REV):
            aid = str(row["article_id"])
            if aid not in seen:
                seen.add(aid)
                out.append((f"quality-{aid}", _context(row)))
    return out


def _contractnli_candidates() -> list[tuple[str, str]]:
    from datasets import load_dataset

    from .benchmarks.contractnli import _REV, _context

    out, seen = [], set()
    for split in ("train", "validation", "test"):
        url = (f"https://huggingface.co/datasets/kiddothe2b/contract-nli/resolve/{_REV}/"
               f"contractnli_b/{split}/0000.parquet")
        for row in load_dataset("parquet", data_files={split: url}, split=split):
            key = hashlib.sha256(str(row["premise"]).encode()).hexdigest()[:16]
            if key not in seen:
                seen.add(key)
                out.append((f"contractnli-{key}", _context(row)))
    return out


def _bamboo_candidates() -> list[tuple[str, str]]:
    """Every paper in the paperqa raw files (lenient parse, including lines the clean-row filter drops)."""
    from .benchmarks.bamboo import _context, _download

    out, seen = [], set()
    for fname in ("paperqa_4k.jsonl", "paperqa_16k.jsonl"):
        for line in _download(fname).read_text(encoding="utf-8").splitlines():
            try:
                raw = json.loads(line, strict=False)
            except json.JSONDecodeError:
                continue
            content = str(raw.get("content", "")).strip()
            key = hashlib.sha256(content.encode()).hexdigest()[:16]
            if content and key not in seen:
                seen.add(key)
                out.append((f"bamboo-{key}", _context({"content": content}, kind="Paper")))
    return out


CANDIDATES = {"quality": _quality_candidates, "contractnli": _contractnli_candidates, "bamboo": _bamboo_candidates}


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def build(name: str, force: bool = False) -> Path:
    if name == "longqa":
        return build_mixed(force)
    path = corpus_path(name)
    if path.exists() and not force:
        return path
    test = eval_doc_keys(BENCH[name])
    rows, dropped = [], 0
    for doc_id, text in sorted(CANDIDATES[name]()):
        if _norm_key(_body(text)) in test:
            dropped += 1
            continue
        rows.append({"id": doc_id, "source": name, "text": text})
    print(f"[evalmatched] {name}: kept {len(rows)} docs; excluded {dropped} eval documents "
          f"(eval scores {len(test)} documents)", flush=True)
    _write(path, rows)
    return path


# ---- legacy MIXED corpus (longqa-v1): kept so recorded results stay reproducible ----

CAP = {"quality": 150, "contractnli": 150, "bamboo_paperqa": 150}


def build_mixed(force: bool = False) -> Path:
    from datasets import load_dataset

    path = corpus_path("longqa")
    if path.exists() and not force:
        return path
    from .benchmarks.bamboo import _records as b_records
    from .benchmarks.contractnli import _REV as C_REV
    from .benchmarks.contractnli import _context as c_context
    from .benchmarks.contractnli import _records as c_records
    from .benchmarks.quality import _REV as Q_REV
    from .benchmarks.quality import _context as q_context
    from .benchmarks.bamboo import _context as b_context

    q = {}
    for row in load_dataset("tasksource/QuALITY", split="train", revision=Q_REV):
        q.setdefault(str(row["article_id"]), q_context(row))
    q_test = {_norm_key(str(r["article"])) for r in load_dataset("tasksource/QuALITY", split="validation", revision=Q_REV)}
    url = f"https://huggingface.co/datasets/kiddothe2b/contract-nli/resolve/{C_REV}/contractnli_b/train/0000.parquet"
    c = {}
    for row in load_dataset("parquet", data_files={"train": url}, split="train"):
        c.setdefault(hashlib.sha256(str(row["premise"]).encode()).hexdigest()[:16], c_context(row))
    c_test = {_norm_key(str(r["premise"])) for r in c_records()}
    b = {}
    for row in b_records("paperqa_4k.jsonl"):
        b.setdefault(hashlib.sha256(str(row["content"]).encode()).hexdigest()[:16], b_context(row, kind="Paper"))
    b_test = {_norm_key(str(r["content"])) for r in b_records("paperqa_16k.jsonl")}
    rows: list[dict[str, Any]] = []
    for source, docs, test in (("quality", {f"quality-{k}": v for k, v in q.items()}, q_test),
                               ("contractnli", {f"contractnli-{k}": v for k, v in c.items()}, c_test),
                               ("bamboo_paperqa", {f"bamboo-{k}": v for k, v in b.items()}, b_test)):
        kept = 0
        for doc_id, text in sorted(docs.items()):
            if kept >= CAP[source]:
                break
            if _norm_key(_body(text)) in test:
                continue
            rows.append({"id": doc_id, "source": source, "text": text})
            kept += 1
    _write(path, rows)
    return path


# ---- loader / pin ----

def corpus_name(dataset: DatasetPin) -> str:
    return dataset.dataset_id[len(PREFIX):].rsplit("-v", 1)[0]


def records(name: str = "longqa") -> list[dict[str, Any]]:
    path = corpus_path(name)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: build it first with `python -m kvt.evalmatched {name}`")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def pin(name: str = "longqa") -> DatasetPin:
    """DatasetPin for one corpus; revision = file sha256 (or 'unbuilt' before the build)."""
    path = corpus_path(name)
    rev = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "unbuilt"
    return DatasetPin(dataset_id=dataset_id(name), name=None, split=SPLIT, revision=rev, text_key="text", id_key="id")


def is_evalmatched(dataset: DatasetPin) -> bool:
    return dataset.dataset_id.startswith(PREFIX)


if __name__ == "__main__":
    import sys
    from collections import Counter

    force = bool(os.environ.get("KVT_EVALMATCHED_FORCE"))
    for n in sys.argv[1:] or list(BENCH):
        p = build(n, force=force)
        rs = records(n)
        print(f"[evalmatched] {p}: {len(rs)} docs {dict(Counter(r['source'] for r in rs))}", flush=True)
    os._exit(0)  # HF streaming/download threads can hang interpreter exit
