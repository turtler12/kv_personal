"""Eval-matched calibration corpora for the long-context QA benchmarks (an explicit, opt-in experiment).

Default mapper fits use FineWeb only. These corpora answer a different question: does fitting the map on
text from the SAME distribution as one eval help? One corpus PER BENCHMARK, so each benchmark's mapper is
fit only on that benchmark's own kind of document:

  - ``quality``      : QuALITY articles (train + validation splits),
  - ``contractnli``  : ContractNLI contracts (contractnli_b train + validation + test),
  - ``bamboo``       : BAMBOO PaperQA papers (paperqa_4k + paperqa_16k raw files, every parseable line).
  - ``findver``      : FinDVer filings (all 600; the eval scores the 111 filings <= 28k tokens, so 489 remain:
    483 reach 16k tokens -> also supports the large 200 + 6 x 16k shape).
  - ``marathon_wiki``: LooGLE's Wikipedia articles minus the evaluated ones (kvt/benchmarks/marathon_wiki.py split:
    56 articles >= 16k tokens -> the 50 + 6 x 16k shape; too few for a separate calibration stage).
  - ``longhealth_f1`` / ``longhealth_f2``: LongHealth has only 20 patients and ALL are evaluated, so it uses a
    2-FOLD PATIENT SPLIT: f1 = records of patients 01-10 (scores patients 11-20), f2 = patients 11-20 (scores
    01-10). Each patient record is cut into consecutive ~2048-token windows (one record ~10-13k tokens).
    The fold mapper is only ever scored on the OTHER fold's patients (enforced in tools/sweep1006.qa_rows).

Each corpus holds the prefill-span text (exactly the benchmark's ``context``, e.g. "Contract:\\n<premise>\\n\\n")
of every document of that benchmark EXCEPT the documents the eval actually scores (the 500 evaluated rows'
documents, recomputed with the same deterministic selection as the eval). Overlap is checked on a
normalised body prefix, so the test documents are exactly the original eval documents and none of them is in
the corpus. Built to ``$HF_HOME/kvt-raw/evalmatched/<name>-v1.jsonl`` (rows: id, source, text); the file's
sha256 is the DatasetPin revision, so a changed corpus changes every store key.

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
BENCH = {"quality": "quality", "contractnli": "contractnli", "bamboo": "bamboo_paperqa_16k", "findver": "findver",
         "marathon_wiki": "marathon_wiki",
         # the document-sampled evals (kvt/benchmarks/doc_sampled.py) score MORE documents -> their own corpora
         "quality_d50q10": "quality_d50q10", "contractnli_d50q10": "contractnli_d50q10"}
LONGHEALTH_FOLDS = {"longhealth_f1": [f"patient_{i:02d}" for i in range(1, 11)],
                    "longhealth_f2": [f"patient_{i:02d}" for i in range(11, 21)]}
LH_WINDOW = 2100  # tokens per window before re-tokenisation (selection then clips to the preset's 2048)


def longhealth_test_patients(fold: str) -> set[str]:
    """Patients a fold's mapper may be scored on: exactly the OTHER fold's patients."""
    train = set(LONGHEALTH_FOLDS[fold])
    return {p for f, ps in LONGHEALTH_FOLDS.items() for p in ps} - train


def dataset_id(name: str) -> str:
    return f"{PREFIX}{name}-v1"


def corpus_path(name: str) -> Path:
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return root / "kvt-raw" / "evalmatched" / f"{name}-v1.jsonl"


def _norm_key(text: str) -> str:
    """Overlap key: first 2000 non-space chars of the document body, lowercased."""
    body = re.sub(r"\s+", "", text)[:2000].lower()
    return hashlib.sha256(body.encode()).hexdigest()


def _body(text: str) -> str:
    """Strip the benchmark's context header so overlap keys compare document bodies."""
    for head in ("Contract:\n", "Paper:\n", "Report:\n", "Article:\n"):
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


def _findver_candidates() -> list[tuple[str, str]]:
    """Every FinDVer filing (with or without claims), in the benchmark's prefill-span format."""
    from .benchmarks.findver import _context, report_names, report_text

    return [(f"findver-{n.removesuffix('.json')}", _context({"document": report_text(n)})) for n in report_names()]


def _marathon_wiki_candidates() -> list[tuple[str, str]]:
    """Every LooGLE Wikipedia article (the benchmark's documents), in the prefill-span format."""
    from .benchmarks.marathon_wiki import _context, articles

    return [(f"marathon_wiki-{k}", _context({"document": t})) for k, t in sorted(articles().items())]


def _longhealth_windows(fold: str) -> list[tuple[str, str]]:
    """Consecutive non-overlapping ~LH_WINDOW-token windows of the training fold's patient records."""
    from transformers import AutoTokenizer

    from .benchmarks.longhealth import _records
    from .registry import resolve

    p = resolve("1.7B")
    tok = AutoTokenizer.from_pretrained(p.model_id, revision=p.revision)
    records = {}
    for r in _records():
        records.setdefault(str(r["patient_id"]), r["context_text"])
    out = []
    for pid in LONGHEALTH_FOLDS[fold]:
        ids = tok.encode(records[pid], add_special_tokens=False)
        for w in range(len(ids) // LH_WINDOW):
            out.append((f"{pid}-w{w:02d}", tok.decode(ids[w * LH_WINDOW:(w + 1) * LH_WINDOW])))
    return out


CANDIDATES = {"quality": _quality_candidates, "contractnli": _contractnli_candidates, "bamboo": _bamboo_candidates,
              "findver": _findver_candidates, "marathon_wiki": _marathon_wiki_candidates,
              "quality_d50q10": _quality_candidates, "contractnli_d50q10": _contractnli_candidates}


def _write(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    with tmp.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def build(name: str, force: bool = False) -> Path:
    path = corpus_path(name)
    if path.exists() and not force:
        return path
    if name in LONGHEALTH_FOLDS:  # patient split instead of eval-document exclusion (all patients are evaluated)
        rows = [{"id": i, "source": name, "text": t} for i, t in _longhealth_windows(name)]
        print(f"[evalmatched] {name}: {len(rows)} windows from patients {LONGHEALTH_FOLDS[name][0]}.."
              f"{LONGHEALTH_FOLDS[name][-1]} (scored only on the other fold)", flush=True)
        _write(path, rows)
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


# ---- loader / pin ----

def corpus_name(dataset: DatasetPin) -> str:
    return dataset.dataset_id[len(PREFIX):].rsplit("-v", 1)[0]


def records(name: str) -> list[dict[str, Any]]:
    path = corpus_path(name)
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: build it first with `python -m kvt.evalmatched {name}`")
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def pin(name: str) -> DatasetPin:
    """DatasetPin for one corpus; revision = file sha256 (or 'unbuilt' before the build)."""
    path = corpus_path(name)
    rev = hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else "unbuilt"
    return DatasetPin(dataset_id=dataset_id(name), name=None, split=SPLIT, revision=rev, text_key="text", id_key="id")


def is_evalmatched(dataset: DatasetPin) -> bool:
    """True for an opt-in LOCAL calibration corpus: an eval-matched corpus (this module) or a domain-matched pool
    (kvt/domain.py). learn's FineWeb-only ridge_distill guard admits these, and KVLingo distillation draws its
    docs from the SAME corpus instead of FineWeb (kvt/distill.py). Selection dispatches on kvt.domain.is_domain."""
    from .domain import is_domain

    return dataset.dataset_id.startswith(PREFIX) or is_domain(dataset)


if __name__ == "__main__":
    import sys
    from collections import Counter

    force = bool(os.environ.get("KVT_EVALMATCHED_FORCE"))
    for n in sys.argv[1:] or list(BENCH):
        p = build(n, force=force)
        rs = records(n)
        print(f"[evalmatched] {p}: {len(rs)} docs {dict(Counter(r['source'] for r in rs))}", flush=True)
    os._exit(0)  # HF streaming/download threads can hang interpreter exit
