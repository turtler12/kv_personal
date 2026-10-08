"""Domain-matched calibration pools (opt-in experiment): the SAME recipe as a FineWeb preset, different text.

Question answered: how much does the training-document DISTRIBUTION matter? A ``domain-<pool>-<L>k-s16``
preset (kvt/calibration.py) is its FineWeb sibling (``fineweb-16k-s16`` / ``fineweb-32k-s16-x``) with only the
corpus swapped -- same base docs (50 train + 6 selection), tokens per doc, capture stride, eligibility length,
namespace; and the learned stages (HeteroFold calibration docs, KVLingo distillation docs) draw from the SAME
domain pool (``evalmatched.is_evalmatched`` admits these pins, so ``disjoint_docs`` streams the domain corpus).

Pools (each matched to one long-QA benchmark, built from a pinned HF revision):

  - ``gutenberg-scifi`` (QuALITY: pulp sci-fi stories): ``sedthh/gutenberg_english`` books whose Gutenberg
    metadata marks science fiction -- LCSH ``subjects`` containing "Science fiction" OR the ``bookshelves``
    "Science Fiction" shelf. Only ~450 such works reach 32k tokens (most are magazine short stories), too few
    for KVLingo at 32k (56 base + 525 distillation docs), hence also
  - ``gutenberg-sff`` (same source/cleaning): science fiction OR fantasy fiction/literature OR utopias/dystopias
    (speculative fiction), which supports 32k.
    sedthh already strips the PG header/footer; any remaining ``*** START/END OF``
    blocks, "End of (the) Project Gutenberg ..." tails and paragraphs mentioning Project Gutenberg (license
    text) are removed, page/illustration markers dropped, and sedthh's line format (soft wrap = 2 CRLFs,
    paragraph = 1 CRLF) is unwrapped to plain paragraphs.
  - ``contracts`` (ContractNLI: NDAs from EDGAR): ``pile-of-law/pile-of-law`` ``atticus_contracts`` (EDGAR
    material contracts), rows [0, CONTRACT_ROWS) of shards ``train.atticus_contracts.{0,1}`` (concatenated);
    NBSPs/space runs and image references normalised.

Filters, in order: clean -> keep docs with >= MIN_CHARS chars -> truncate to MAX_CHARS chars (at a space) ->
dedupe (normalised-prefix key; for Gutenberg also normalised title+author) -> DECONTAMINATE: drop every doc
sharing ANY word-level 13-gram with ANY document of the matched benchmark (QuALITY: every article of every
split of the pinned mirror; ContractNLI: every contract of contractnli_a + contractnli_b, all splits).

Files: ``$HF_HOME/kvt-raw/domain/<pool>-v1.jsonl`` (``{row, id, text}`` per kept doc, source order) and the
sidecar ``<pool>-v1.json`` (source pin, filter counts, decontamination details, sha256, Qwen3 length counts).
The pool's DatasetPin revision is the jsonl sha256 (from the sidecar), so a rebuilt pool changes every key.

Build (CPU; run on the pod):  python -m kvt.domain build [pool ...] [--procs 16]   (idempotent; + length stats)
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .registry import DatasetPin

PREFIX = "kvt-domain/"
VERSION = "v1"
SPLIT = "train"
MIN_CHARS = 1_024            # complete for >= 1,024-token eligibility (a token spans >= 1 char outside rare unicode)
MAX_CHARS = 6 * 32_768       # 196,608 chars: >= 32,768 tokens for any doc under 6 chars/token (checked by `stats`)
NGRAM = 13
CONTRACT_ROWS = 200_000
LENGTHS = (1_024, 16_384, 32_768)


@dataclass(frozen=True)
class Source:
    kind: str                     # "gutenberg" | "contracts" (reader + cleaner)
    dataset_id: str
    revision: str
    files: tuple[str, ...]
    bench: str
    rows: tuple[int, int] | None = None   # absolute rows over the concatenated files
    match: tuple[str, ...] = ()   # gutenberg: keep a book iff METADATA subjects/bookshelves contain any of these
    note: str = ""


_GUTENBERG = ("sedthh/gutenberg_english", "28973b04f28fd7be4a6186a042bc26159d4366ca", ("data/*.parquet",), "quality")
_SFF = ("science fiction", "fantasy fiction", "fantasy literature", "utopias", "utopian fiction", "dystopias")
SOURCES: dict[str, Source] = {
    "gutenberg-scifi": Source("gutenberg", *_GUTENBERG, match=("science fiction",),
                              note="METADATA.subjects or METADATA.bookshelves contains 'science fiction'"),
    "gutenberg-sff": Source("gutenberg", *_GUTENBERG, match=_SFF,
                            note=f"METADATA.subjects or METADATA.bookshelves contains any of {list(_SFF)}"),
    "contracts": Source(
        "contracts", "pile-of-law/pile-of-law", "2e96169e7e4b43f8ea36230515ebb44b27423b94",
        ("data/train.atticus_contracts.0.jsonl.xz", "data/train.atticus_contracts.1.jsonl.xz"), "contractnli",
        rows=(0, CONTRACT_ROWS),
        note="atticus_contracts (EDGAR material contracts), rows [0, CONTRACT_ROWS) of shards 0+1 concatenated"),
}


# ---- paths / pin / loader (used by kvt/calibration.py) ----

def pool_dir() -> Path:
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return root / "kvt-raw" / "domain"


def pool_path(name: str) -> Path:
    return pool_dir() / f"{name}-{VERSION}.jsonl"


def meta_path(name: str) -> Path:
    return pool_dir() / f"{name}-{VERSION}.json"


def dataset_id(name: str) -> str:
    return f"{PREFIX}{name}-{VERSION}"


def is_domain(dataset: DatasetPin) -> bool:
    return dataset.dataset_id.startswith(PREFIX)


def pool_name(dataset: DatasetPin) -> str:
    return dataset.dataset_id[len(PREFIX):].rsplit("-v", 1)[0]


def pin(name: str) -> DatasetPin:
    """DatasetPin of one pool; revision = the jsonl sha256 recorded by the build ('unbuilt' before it)."""
    if name not in SOURCES:
        raise KeyError(f"unknown domain pool {name!r}; known: {sorted(SOURCES)}")
    meta = meta_path(name)
    rev = json.loads(meta.read_text()).get("sha256", "unbuilt") if meta.exists() else "unbuilt"
    return DatasetPin(dataset_id=dataset_id(name), name=None, split=SPLIT, revision=rev, text_key="text", id_key="id")


_RECORDS: dict[tuple[str, str], list[dict[str, Any]]] = {}


def records(name: str, revision: str | None = None) -> list[dict[str, Any]]:
    """The pool's rows (source order). Checks the sidecar's doc count and the requested revision (sha256)."""
    path, meta = pool_path(name), meta_path(name)
    if not (path.exists() and meta.exists()):
        raise FileNotFoundError(f"{path} missing: build it first with `python -m kvt.domain build {name}`")
    info = json.loads(meta.read_text())
    if revision is not None and revision != info.get("sha256"):
        raise ValueError(f"domain pool {name}: preset pins revision {revision}, sidecar has {info.get('sha256')}")
    key = (name, info["sha256"])
    if key not in _RECORDS:
        # split on b"\n" only: str.splitlines() also breaks on U+2028/U+0085, which json.dumps leaves unescaped
        rows = [json.loads(line) for line in path.read_bytes().split(b"\n") if line.strip()]
        if len(rows) != info["docs"]:
            raise ValueError(f"domain pool {name}: {len(rows)} docs on disk, sidecar says {info['docs']}")
        _RECORDS.clear()  # keep one pool resident at a time
        _RECORDS[key] = rows
    return _RECORDS[key]


# ---- cleaning ----

_PG_START = re.compile(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG[^\n]*", re.I)
_PG_END = re.compile(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG|End of (?:the )?Project Gutenberg|"
                     r"\*END\*THE SMALL PRINT", re.I)
_PG_MARK = re.compile(r"\[(?:Pg|Page)\s*[\divxlcdm]+\]|\{pg\s*[\divxlcdm]+\}|\[Illustration[^\]]{0,500}\]", re.I)


def clean_gutenberg(text: str) -> str:
    t = text
    m = _PG_START.search(t)
    if m:
        t = t[m.end():]
    m = _PG_END.search(t)
    if m:
        t = t[:m.start()]
    t = t.replace("\r\n", "\n").replace("\r", "\n")
    # sedthh line format: a soft wrap inside a paragraph is "\n\n", a paragraph break "\n", a section break 3+.
    t = re.sub(r"\n+", lambda m: " " if len(m.group()) == 2 else ("\n" if len(m.group()) == 1 else "\n\n"), t)
    t = _PG_MARK.sub("", t)
    t = re.sub(r"[ \t ]+", " ", t)
    paras = [p.strip() for p in t.split("\n")]
    paras = [p for p in paras if "project gutenberg" not in p.lower() and "gutenberg.org" not in p.lower()]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(paras)).strip()


def clean_contract(text: str) -> str:
    t = text.replace("\r\n", "\n").replace("\r", "\n")
    t = re.sub(r"\[[^\]\n]{0,200}\.(?:jpg|jpeg|gif|png)\]", "", t, flags=re.I)
    t = re.sub(r"[ \t    ]+", " ", t)
    t = "\n".join(line.strip() for line in t.split("\n"))
    return re.sub(r"\n{3,}", "\n\n", t).strip()


def truncate(text: str, max_chars: int = MAX_CHARS) -> str:
    if len(text) <= max_chars:
        return text
    cut = text.rfind(" ", 0, max_chars)
    return text[: cut if cut > max_chars // 2 else max_chars]


# ---- word-level 13-grams ----

_WORD = re.compile(r"[^\W_]+")


def words(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFKC", text).lower())


def ngram_hashes(text: str, n: int = NGRAM) -> set[int]:
    """64-bit blake2b of each word-level n-gram (stable across processes, unlike hash())."""
    w = words(text)
    return {int.from_bytes(hashlib.blake2b(" ".join(w[i:i + n]).encode(), digest_size=8).digest(), "little")
            for i in range(len(w) - n + 1)}


def _norm_key(text: str) -> str:
    return hashlib.sha256(re.sub(r"\s+", "", text)[:2000].lower().encode()).hexdigest()


# ---- sources ----

def _files(src: Source) -> list[Path]:
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download(src.dataset_id, repo_type="dataset", revision=src.revision,
                                  allow_patterns=list(src.files)))
    out = sorted(p for pat in src.files for p in root.glob(pat))
    if not out:
        raise FileNotFoundError(f"no files {src.files} in {root}")
    return out


def _raw(name: str) -> Iterator[dict[str, Any]]:
    """(row, id, text, extra) in source order; ``row`` = absolute row of the source file(s)."""
    src = SOURCES[name]
    if src.kind == "gutenberg":
        import pyarrow.parquet as pq

        row = 0
        for f in _files(src):
            t = pq.read_table(f, columns=["TEXT", "METADATA"])
            texts, metas = t.column("TEXT").to_pylist(), t.column("METADATA").to_pylist()
            del t
            for text, meta in zip(texts, metas):
                m = json.loads(meta)
                tags = f"{m.get('subjects', '')};{m.get('bookshelves', '')}".lower()
                if any(x in tags for x in src.match):
                    yield {"row": row, "id": f"pg{m['text_id']}", "text": text,
                           "title": str(m.get("title", "")), "authors": str(m.get("authors", ""))}
                row += 1
    elif src.kind == "contracts":
        import lzma

        start, end = src.rows
        row = 0
        for f in _files(src):
            shard = re.search(r"\.(\d+)\.jsonl", f.name).group(1)
            with lzma.open(f, "rt", encoding="utf-8") as fh:
                for i, line in enumerate(fh):
                    if row >= end:
                        return
                    if row >= start:
                        yield {"row": row, "id": f"atticus{shard}-{i}", "text": json.loads(line)["text"]}
                    row += 1
        if row < end:
            raise RuntimeError(f"{name}: source ended at row {row}, expected {end}")
    else:
        raise KeyError(name)


def benchmark_docs(bench: str) -> list[tuple[str, str]]:
    """Every document of the matched benchmark, all splits of the pinned mirror (the eval-matched candidates)."""
    from . import evalmatched

    if bench == "quality":
        return evalmatched._quality_candidates()  # tasksource/QuALITY train + validation (the mirror's splits)
    if bench == "contractnli":
        from datasets import load_dataset

        from .benchmarks.contractnli import _REV

        out, seen = list(evalmatched._contractnli_candidates()), set()  # contractnli_b train/validation/test
        seen = {t for _, t in out}
        for split in ("train", "validation", "test"):  # contractnli_a: the same corpus in another layout
            url = (f"https://huggingface.co/datasets/kiddothe2b/contract-nli/resolve/{_REV}/"
                   f"contractnli_a/{split}/0000.parquet")
            for r in load_dataset("parquet", data_files={split: url}, split=split):
                t = str(r["premise"])
                if t not in seen:
                    seen.add(t)
                    out.append((f"contractnli_a-{hashlib.sha256(t.encode()).hexdigest()[:16]}", t))
        return out
    raise KeyError(bench)


# ---- build ----

_BENCH: set[int] = set()   # benchmark n-gram hashes, inherited by forked workers
_CLEAN = {"gutenberg": clean_gutenberg, "contracts": clean_contract}


def _work(args: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    name, rec = args
    text = truncate(_CLEAN[SOURCES[name].kind](rec["text"]))
    out = {k: v for k, v in rec.items() if k != "text"} | {"chars": len(text)}
    if len(text) < MIN_CHARS:
        return out | {"short": True}
    hits = ngram_hashes(text) & _BENCH
    return out | {"text": text, "key": _norm_key(text), "hits": sorted(hits)}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def _params(name: str) -> dict[str, Any]:
    s = SOURCES[name]
    return {"pool": name, "version": VERSION, "source": s.dataset_id, "source_revision": s.revision,
            "source_files": list(s.files), "source_rows": list(s.rows) if s.rows else None, "filter": s.note,
            "bench": s.bench, "match": list(s.match), "min_chars": MIN_CHARS, "max_chars": MAX_CHARS, "ngram": NGRAM}


def build(name: str, *, procs: int = 16, log: Any = print) -> dict[str, Any]:
    """Clean, length-filter, truncate, dedupe and 13-gram-decontaminate one pool; idempotent."""
    import multiprocessing as mp

    params = _params(name)
    out, meta = pool_path(name), meta_path(name)
    if meta.exists() and out.exists():
        done = json.loads(meta.read_text())
        if all(done.get(k) == v for k, v in params.items()):
            log(f"{out} already built ({done['docs']} docs)")
            return done
    t0 = time.time()
    bench = benchmark_docs(SOURCES[name].bench)
    bench_grams: dict[int, set[str]] = {}
    for doc_id, text in bench:
        for h in ngram_hashes(text):
            bench_grams.setdefault(h, set()).add(doc_id)
    _BENCH.clear()
    _BENCH.update(bench_grams)
    log(f"[domain] {name}: {len(bench)} {SOURCES[name].bench} docs -> {len(_BENCH):,d} distinct {NGRAM}-grams")
    counts: Counter = Counter()
    kept: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    seen_titles: set[str] = set()
    removed: list[dict[str, Any]] = []
    hit_df: Counter = Counter()  # benchmark n-gram -> number of pool docs containing it (boilerplate diagnostic)
    ctx = mp.get_context("fork")
    with ctx.Pool(procs) as pool:
        for r in pool.imap(_work, ((name, rec) for rec in _raw(name)), chunksize=4):
            counts["source_docs"] += 1
            if r.get("short"):
                counts["dropped_short"] += 1
                continue
            counts["truncated"] += r["chars"] >= MAX_CHARS - 1000
            title = re.sub(r"\W+", " ", f"{r.get('title', '')}|{r.get('authors', '')}".lower()).strip()
            if r["key"] in seen_keys or (SOURCES[name].kind == "gutenberg" and title in seen_titles):
                counts["dropped_duplicate"] += 1
                continue
            seen_keys.add(r["key"])
            seen_titles.add(title)
            if r["hits"]:
                counts["dropped_13gram"] += 1
                hit_df.update(r["hits"])
                docs = sorted({d for h in r["hits"] for d in bench_grams[h]})
                removed.append({"id": r["id"], "chars": r["chars"], "n_hits": len(r["hits"]), "bench_docs": docs[:5],
                                "n_bench_docs": len(docs), "hits": r["hits"]})
                continue
            kept.append({"row": r["row"], "id": r["id"], "text": r["text"]})
            if counts["source_docs"] % 2000 == 0:
                log(f"  {counts['source_docs']:,d} source docs, kept {len(kept):,d}  ({time.time() - t0:.0f}s)")
    # diagnostic: removals explained ONLY by n-grams found in >= 20 pool docs (generic boilerplate) vs specific
    common = {h for h, c in hit_df.items() if c >= 20}
    counts["dropped_13gram_only_common"] = sum(not (set(r["hits"]) - common) for r in removed)
    counts["dropped_13gram_ge_100_hits"] = sum(r["n_hits"] >= 100 for r in removed)
    counts["docs"] = len(kept)
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept).encode("utf-8")
    tmp = out.with_name(f".{out.name}.tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, out)
    sample = [{k: v for k, v in r.items() if k != "hits"} for r in sorted(removed, key=lambda r: -r["n_hits"])[:40]]
    done = params | dict(counts) | {
        "sha256": hashlib.sha256(payload).hexdigest(), "bench_docs": len(bench), "bench_ngrams": len(_BENCH),
        "removed_13gram_sample": sample,
        "removed_13gram_hit_hist": dict(Counter(min(r["n_hits"], 100) // 10 * 10 for r in removed)),
        "built_seconds": round(time.time() - t0)}
    _write_json(meta, done)
    log(f"[domain] {name}: {json.dumps({k: v for k, v in done.items() if k not in ('removed_13gram_sample',)})}")
    return done


def stats(name: str, *, procs: int = 16, lengths: tuple[int, ...] = LENGTHS) -> dict[str, Any]:
    """Qwen3 token counts of every pool doc -> docs reaching each length (+ chars/token range) -> sidecar."""
    import multiprocessing as mp

    rows = records(name)
    with mp.get_context("fork").Pool(procs, initializer=_tok_init) as pool:
        ntok = pool.map(_ntok, [r["text"] for r in rows], chunksize=8)
    cpt = [len(r["text"]) / n for r, n in zip(rows, ntok) if n]
    info = {"qwen3_docs_reaching_tokens": {str(n): sum(t >= n for t in ntok) for n in lengths},
            "qwen3_tokens_total": sum(ntok), "chars_per_token_min": round(min(cpt), 3),
            "chars_per_token_max": round(max(cpt), 3),
            # truncated docs that still fall short of 32k tokens (would have been eligible untruncated?)
            "truncated_below_32k": sum(len(r["text"]) >= MAX_CHARS - 1000 and t < 32_768 for r, t in zip(rows, ntok))}
    meta = meta_path(name)
    _write_json(meta, json.loads(meta.read_text()) | info)
    return info


_TOK: Any = None


def _tok_init() -> None:
    global _TOK
    from transformers import AutoTokenizer

    from .registry import resolve

    p = resolve("1.7B")
    _TOK = AutoTokenizer.from_pretrained(p.model_id, revision=p.revision)


def _ntok(text: str) -> int:
    return len(_TOK.encode(text.strip(), add_special_tokens=False))


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build", "stats"])
    ap.add_argument("pools", nargs="*", default=list(SOURCES))
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    for p in a.pools:
        if a.cmd == "build":
            build(p, procs=a.procs, log=lambda m: print(m, flush=True))
        print(json.dumps({p: stats(p, procs=a.procs)}), flush=True)  # Qwen3 length counts -> sidecar
    sys.stdout.flush()
    os._exit(0)  # HF download threads can hang interpreter exit
