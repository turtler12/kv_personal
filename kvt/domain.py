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

  - ``edgar-10k`` (FinDVer: 10-K / 10-Q filings of 2024): ``eloukas/edgar-corpus`` 10-K filings of fiscal years
    2019-2020 (the repo's ``{2019,2020}/{test,validate}.jsonl`` files), items 1..15 concatenated in item order
    (whitespace normalised). Decontamination drops ~60% (the same companies' earlier 10-Ks share their business
    descriptions with FinDVer's filings); 2020/test alone left only 198 docs >= 16k tokens.
    Plain extracted text: FinDVer's filings keep their tables as markdown, these do not (format caveat).
  - ``wikipedia`` (Marathon-Wiki: long Wikipedia articles from LooGLE): ``wikimedia/wikipedia`` ``20231101.en``,
    first parquet shard (articles in dump order); whitespace normalised.

Filters, in order: clean -> keep docs with >= MIN_CHARS chars -> truncate to MAX_CHARS chars (at a space) ->
dedupe (normalised-prefix key; for Gutenberg also normalised title+author) -> DECONTAMINATE: drop every doc
sharing ANY word-level 13-gram with ANY document of the matched benchmark (QuALITY: every article of every
split of the pinned mirror; ContractNLI: every contract of contractnli_a + contractnli_b, all splits; FinDVer:
all 600 filings) -- refined to distinctive n-grams, see the decontamination rule above ``build``.

Files: ``$HF_HOME/kvt-raw/domain/<pool>-v1.jsonl`` (``{row, id, text}`` per kept doc, source order) and the
sidecar ``<pool>-v1.json`` (source pin, filter counts, decontamination details, sha256, Qwen3 length counts).
The pool's DatasetPin revision is the jsonl sha256 (from the sidecar), so a rebuilt pool changes every key.

  - ``generic-mix`` (Source kind "mix"; kvt/generic_data.py): the GENERIC base pool -- five source families (code,
    dialogue, web, puzzle, chat), each doc a concatenation of same-source rows packed to >= 32,768 Qwen3 tokens, 48 docs
    per family, decontaminated against SEVERAL benchmarks (``Source.bench`` is a tuple: ZebraLogic strict, DevEval /
    QMSum / the long-QA evals refined); built by ``kvt.generic_data.build_pool`` (see that module).

Build (CPU; run on the pod):  python -m kvt.domain build [pool ...] [--procs 16]   (idempotent; + length stats)
``$KVT_DOMAIN_DIR`` overrides the pool directory (default ``$HF_HOME/kvt-raw/domain``; e.g. build on local disk, then
copy the jsonl + sidecar once to the volume).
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
    kind: str                     # "gutenberg" | "contracts" | "edgar" | "wikipedia" (reader + cleaner) | "mix"
    dataset_id: str
    revision: str
    files: tuple[str, ...]
    bench: str | tuple[str, ...]  # the benchmark(s) the pool is decontaminated against (a tuple: several)
    rows: tuple[int, int] | None = None   # absolute rows over the concatenated files (None = all)
    match: str = ""               # gutenberg: keep a book iff this regex matches its lowercased subjects;bookshelves
    note: str = ""


_GUTENBERG = ("sedthh/gutenberg_english", "28973b04f28fd7be4a6186a042bc26159d4366ca", ("data/*.parquet",), "quality")
_ATTICUS = ("pile-of-law/pile-of-law", "2e96169e7e4b43f8ea36230515ebb44b27423b94")
SOURCES: dict[str, Source] = {
    # The pools used by the experiment (fiction in general / EDGAR contracts in general):
    "gutenberg-fiction": Source("gutenberg", *_GUTENBERG, match=r"(?<!non)fiction|short stories",
                                note="regex (?<!non)fiction|short stories on METADATA 'subjects;bookshelves' (lowercased)"),
    "atticus-contracts": Source("contracts", *_ATTICUS, ("data/train.atticus_contracts.0.jsonl.xz",), "contractnli",
                                note="atticus_contracts (EDGAR material contracts), every row of train shard 0"),
    "edgar-10k": Source("edgar", "eloukas/edgar-corpus", "7e90f0f342569b35213445f809cfaf3b91f9964f",
                        ("2019/test.jsonl", "2019/validate.jsonl", "2020/test.jsonl", "2020/validate.jsonl"), "findver",
                        note="EDGAR-CORPUS 10-K filings, fiscal years 2019-2020 (test + validate files), items 1..15 in "
                             "item order"),
    "wikipedia": Source("wikipedia", "wikimedia/wikipedia", "b04c8d1ceb2f5cd4588862100d08de323dccfbaa",
                        ("20231101.en/train-00000-of-00041.parquet",), "marathon_wiki",
                        note="English Wikipedia 2023-11-01 dump, shard 0 of 41 (dump order)"),
    # Earlier, narrower pools (kept for reference, not used): built 2026-10-08 with the first, strict
    # decontamination rule (any shared 13-gram); their sidecars record that build. A rebuild applies the current rule.
    "gutenberg-scifi": Source("gutenberg", *_GUTENBERG, match="science fiction",
                              note="METADATA.subjects or METADATA.bookshelves contains 'science fiction'"),
    "gutenberg-sff": Source("gutenberg", *_GUTENBERG,
                            match="science fiction|fantasy fiction|fantasy literature|utopias|utopian fiction|dystopias",
                            note="science fiction OR fantasy fiction/literature OR utopias/dystopias"),
    "contracts": Source(
        "contracts", *_ATTICUS,
        ("data/train.atticus_contracts.0.jsonl.xz", "data/train.atticus_contracts.1.jsonl.xz"), "contractnli",
        rows=(0, CONTRACT_ROWS),
        note="atticus_contracts (EDGAR material contracts), rows [0, CONTRACT_ROWS) of shards 0+1 concatenated"),
    # GENERIC (not eval-matched) pool: five source families packed to >= 32k tokens (kvt/generic_data.py, build_pool)
    "generic-mix": Source("mix", "kvt.generic_data", "generic-v1", (), ("zebralogic", "deveval", "qmsum", "longqa"),
                          note="code / dialogue / web / puzzle / chat families, same-source rows packed to >= 32,768 "
                               "tokens, 48 docs each, selection keys stratified (kvt/generic_data.py)"),
    # Round-5 extended stage-1 pool (W-DATA5): the same recipe at 120 docs per family (600 docs) drawn from the
    # SCALING-STREAM side of the group hash split -- disjoint from generic-mix, the round-4 self-study and the XL
    # self-study (which excludes this pool's units at its build).
    "generic-mix-600": Source("mix", "kvt.generic_data", "generic-v1", (),
                              ("zebralogic", "deveval", "qmsum", "longqa"),
                              note="generic-mix recipe, 120 docs per family (600 total) from the stream side "
                                   "(kvt/generic_data.py POOL600_NAME; round 5 stage-1 data arm)"),
}


# ---- paths / pin / loader (used by kvt/calibration.py) ----

def pool_dir() -> Path:
    if os.environ.get("KVT_DOMAIN_DIR"):  # e.g. a local-disk build / read (the default is the shared volume's copy)
        return Path(os.environ["KVT_DOMAIN_DIR"])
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


_BLANK = {"text": ""}


def eligible_records(name: str, revision: str | None, min_tokens: int) -> tuple[list[dict[str, Any]], int, bool]:
    """(rows, n_eligible, exact) for selection at eligibility ``min_tokens``.

    Rows whose stored Qwen3 token count (``n_tokens``, written by the build) is below ``min_tokens`` are BLANKED
    (text "") rather than removed, so every doc keeps its absolute row index -- and thus its selection key -- and
    the deterministic order is the same at every length. The exact-length filter would drop those docs anyway;
    blanking only skips tokenising them. ``exact`` = every row carries ``n_tokens`` (pools built before it did not:
    then nothing is blanked and selection tokenises the whole pool, as before).
    """
    rows = records(name, revision)
    exact = all("n_tokens" in r for r in rows)
    if not exact:
        return rows, len(rows), False
    out = [r if r["n_tokens"] >= min_tokens else _BLANK for r in rows]
    return out, sum(r["n_tokens"] >= min_tokens for r in rows), True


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
                if re.search(src.match, tags):
                    yield {"row": row, "id": f"pg{m['text_id']}", "text": text,
                           "title": str(m.get("title", "")), "authors": str(m.get("authors", ""))}
                row += 1
    elif src.kind == "contracts":
        import lzma

        start, end = src.rows or (0, None)
        row = 0
        for f in _files(src):
            shard = re.search(r"\.(\d+)\.jsonl", f.name).group(1)
            with lzma.open(f, "rt", encoding="utf-8") as fh:
                for i, line in enumerate(fh):
                    if end is not None and row >= end:
                        return
                    if row >= start:
                        yield {"row": row, "id": f"atticus{shard}-{i}", "text": json.loads(line)["text"]}
                    row += 1
        if end is not None and row < end:
            raise RuntimeError(f"{name}: source ended at row {row}, expected {end}")
    elif src.kind == "wikipedia":
        import pyarrow.parquet as pq

        row = 0
        for f in _files(src):
            t = pq.read_table(f, columns=["id", "title", "text"])
            ids, titles, texts = (t.column(c).to_pylist() for c in ("id", "title", "text"))
            del t
            for i, title, text in zip(ids, titles, texts):
                yield {"row": row, "id": f"wiki{i}", "text": text, "title": str(title)}
                row += 1
    elif src.kind == "edgar":
        row = 0
        for f in _files(src):
            with f.open(encoding="utf-8") as fh:
                for line in fh:
                    r = json.loads(line)
                    text = "\n\n".join(str(r[k]).strip() for k in _EDGAR_ITEMS if str(r.get(k) or "").strip())
                    yield {"row": row, "id": f"edgar-{r['filename']}", "text": text}
                    row += 1
    else:
        raise KeyError(name)


_EDGAR_ITEMS = tuple(f"section_{s}" for s in ("1", "1A", "1B", "2", "3", "4", "5", "6", "7", "7A", "8", "9", "9A", "9B",
                                              "10", "11", "12", "13", "14", "15"))


def benchmark_docs(bench: str | tuple[str, ...]) -> list[tuple[str, str]]:
    """Every document of the matched benchmark, all splits of the pinned mirror (the eval-matched candidates):
    QuALITY = tasksource/QuALITY train + validation articles (the mirror's only splits); ContractNLI =
    contractnli_b train + validation + test contracts (contractnli_a only holds evidence SPANS of the same
    contracts, which would double-count n-grams in the benchmark document frequency). A tuple of benchmarks = the
    union, ids prefixed ``<bench>:``. The generic benchmarks (``zebralogic``, ``deveval``, ``qmsum``, ``longqa``) are
    kvt.generic_data.bench_docs."""
    from . import evalmatched

    if isinstance(bench, tuple):
        return [(f"{b}:{i}", t) for b in bench for i, t in benchmark_docs(b)]
    if bench in ("zebralogic", "deveval", "qmsum", "longqa"):
        from .generic_data import bench_docs

        return bench_docs(bench)
    if bench == "quality":
        return evalmatched._quality_candidates()
    if bench == "contractnli":
        return evalmatched._contractnli_candidates()
    if bench == "findver":
        return evalmatched._findver_candidates()
    if bench == "marathon_wiki":
        return evalmatched._marathon_wiki_candidates()
    raise KeyError(bench)


# ---- build ----
# Decontamination targets REAL overlap, not shared boilerplate. A benchmark 13-gram is BOILERPLATE if it occurs in
# >= BENCH_COMMON benchmark documents or in >= POOL_COMMON pool documents (standard legal clauses, the Gutenberg
# transcriber's note, stock phrases); the rest are the benchmark documents' DISTINCTIVE 13-grams. A pool doc is
# dropped iff, for some benchmark doc b, it contains >= DROP_FRAC of b's distinctive 13-grams or >= DROP_COUNT of
# them (a ~DROP_COUNT-word verbatim passage) -- or >= COPY_FRAC of b's 13-grams that are rare in the BENCHMARK
# (bench-df < BENCH_COMMON, pool frequency ignored), so a benchmark document copied into many pool docs (which makes
# its n-grams pool-common) is still caught.
BENCH_COMMON = 3
POOL_COMMON = 10
DROP_FRAC = 0.03
DROP_COUNT = 100
COPY_FRAC = 0.3

_BENCH: set[int] = set()   # benchmark n-gram hashes, inherited by forked workers
_CLEAN = {"gutenberg": clean_gutenberg, "contracts": clean_contract, "edgar": clean_contract, "wikipedia": clean_contract}
_TOK: Any = None


def _tok_init() -> None:
    global _TOK
    from transformers import AutoTokenizer
    from transformers.utils import logging as hf_logging

    from .registry import resolve

    hf_logging.set_verbosity_error()  # "sequence longer than max length" warnings: we only count
    p = resolve("1.7B")
    _TOK = AutoTokenizer.from_pretrained(p.model_id, revision=p.revision)


def _work(args: tuple[str, dict[str, Any]]) -> dict[str, Any]:
    name, rec = args
    text = truncate(_CLEAN[SOURCES[name].kind](rec["text"]))
    out = {k: v for k, v in rec.items() if k != "text"} | {"chars": len(text)}
    if len(text) < MIN_CHARS:
        return out | {"short": True}
    return out | {"text": text, "key": _norm_key(text), "hits": sorted(ngram_hashes(text) & _BENCH),
                  "n_tokens": len(_TOK.encode(text.strip(), add_special_tokens=False))}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.tmp")
    tmp.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    os.replace(tmp, path)


def _params(name: str) -> dict[str, Any]:
    from .registry import resolve

    s, tok = SOURCES[name], resolve("1.7B")
    return {"pool": name, "version": VERSION, "source": s.dataset_id, "source_revision": s.revision,
            "source_files": list(s.files), "source_rows": list(s.rows) if s.rows else None, "filter": s.note,
            "bench": list(s.bench) if isinstance(s.bench, tuple) else s.bench, "match": s.match, "min_chars": MIN_CHARS, "max_chars": MAX_CHARS, "ngram": NGRAM,
            "decontam": {"bench_common": BENCH_COMMON, "pool_common": POOL_COMMON, "drop_frac": DROP_FRAC,
                         "drop_count": DROP_COUNT, "copy_frac": COPY_FRAC},
            "n_tokens_tokenizer": [tok.model_id, tok.revision]}


def _span(text: str, grams: set[int], width: int = 40) -> str:
    """The first stretch of ``text`` whose 13-grams are in ``grams`` (for the drop examples)."""
    w = words(text)
    hs = [int.from_bytes(hashlib.blake2b(" ".join(w[i:i + NGRAM]).encode(), digest_size=8).digest(), "little")
          for i in range(len(w) - NGRAM + 1)]
    for i, h in enumerate(hs):
        if h in grams:
            return " ".join(w[i:i + width])
    return ""


def build(name: str, *, procs: int = 16, log: Any = print) -> dict[str, Any]:
    """Clean, length-filter, truncate, dedupe, decontaminate and token-count one pool; idempotent."""
    import multiprocessing as mp

    if SOURCES[name].kind == "mix":  # the generic pool has its own builder (packing, several benchmarks, strata)
        from .generic_data import build_pool

        return build_pool(name, procs=procs, log=log)
    params = _params(name)
    out, meta = pool_path(name), meta_path(name)
    if meta.exists() and out.exists():
        done = json.loads(meta.read_text())
        if all(done.get(k) == v for k, v in params.items()):
            log(f"{out} already built ({done['docs']} docs)")
            return done
    t0 = time.time()
    bench = dict(benchmark_docs(SOURCES[name].bench))
    bench_grams = {b: ngram_hashes(t) for b, t in bench.items()}
    bench_df: Counter = Counter(h for g in bench_grams.values() for h in g)
    _BENCH.clear()
    _BENCH.update(bench_df)
    log(f"[domain] {name}: {len(bench)} {SOURCES[name].bench} docs -> {len(_BENCH):,d} distinct {NGRAM}-grams")
    counts: Counter = Counter()
    cand: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    seen_titles: set[str] = set()
    with mp.get_context("fork").Pool(procs, initializer=_tok_init) as pool:
        for r in pool.imap(_work, ((name, rec) for rec in _raw(name)), chunksize=4):
            counts["source_docs"] += 1
            if counts["source_docs"] % 5000 == 0:
                log(f"  {counts['source_docs']:,d} source docs, {len(cand):,d} candidates ({time.time() - t0:.0f}s)")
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
            cand.append(r)
    # ---- decontamination (needs the pool-wide document frequency of every benchmark n-gram) ----
    pool_df: Counter = Counter(h for r in cand for h in r["hits"])
    boiler = {h for h in _BENCH if bench_df[h] >= BENCH_COMMON or pool_df[h] >= POOL_COMMON}
    distinct = {b: g - boiler for b, g in bench_grams.items()}
    rare = {b: {h for h in g if bench_df[h] < BENCH_COMMON} for b, g in bench_grams.items()}
    owners: dict[int, list[str]] = {}
    for b, g in rare.items():
        for h in g:
            owners.setdefault(h, []).append(b)
    kept, dropped, near = [], [], []
    for r in cand:
        per_b = Counter(b for h in r["hits"] if h not in boiler for b in owners.get(h, ()))
        best = max(per_b, key=lambda b: (per_b[b] / max(len(distinct[b]), 1), per_b[b]), default=None)
        n, frac = (per_b[best], per_b[best] / max(len(distinct[best]), 1)) if best else (0, 0.0)
        per_rare = Counter(b for h in r["hits"] for b in owners.get(h, ()))
        copy_doc = max(per_rare, key=lambda b: per_rare[b] / max(len(rare[b]), 1), default=None)
        copy = per_rare[copy_doc] / max(len(rare[copy_doc]), 1) if copy_doc else 0.0
        info = {"id": r["id"], "bench_doc": best, "shared": n, "frac": round(frac, 4), "copy_doc": copy_doc,
                "copy_frac": round(copy, 4), "n_tokens": r["n_tokens"]}
        if r["hits"]:
            counts["any_shared_13gram"] += 1
        if frac >= DROP_FRAC or n >= DROP_COUNT or copy >= COPY_FRAC:
            counts["dropped_by_copy_only"] += not (frac >= DROP_FRAC or n >= DROP_COUNT)
            dropped.append(info | {"_r": r})
        else:
            if n:
                near.append(info)
            kept.append({"row": r["row"], "id": r["id"], "n_tokens": r["n_tokens"], "text": r["text"]})
    counts["dropped_overlap"] = len(dropped)
    counts["docs"] = len(kept)
    examples = []
    for d in sorted(dropped, key=lambda d: -d["frac"])[:3] + sorted(dropped, key=lambda d: d["frac"])[:2]:
        b = d["bench_doc"] or d["copy_doc"]
        g = distinct[b] if d["bench_doc"] else rare[b]
        examples.append({k: v for k, v in d.items() if k != "_r"} | {
            "pool_span": _span(d["_r"]["text"], g), "bench_span": _span(bench[b], set(d["_r"]["hits"]) & g)})
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in kept).encode("utf-8")
    tmp = out.with_name(f".{out.name}.tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, out)
    ntok = [r["n_tokens"] for r in kept]
    hist = lambda xs: dict(sorted(Counter(min(int(x * 100), 20) if isinstance(x, float) else min(x // 10 * 10, 200)
                                          for x in xs).items()))
    done = params | dict(counts) | {
        "sha256": hashlib.sha256(payload).hexdigest(), "bench_docs": len(bench), "bench_ngrams": len(_BENCH),
        "bench_ngrams_boilerplate": len(boiler),
        "qwen3_docs_reaching_tokens": {str(n): sum(t >= n for t in ntok) for n in LENGTHS},
        "qwen3_tokens_total": sum(ntok),
        "truncated_below_32k": sum(len(r["text"]) >= MAX_CHARS - 1000 and r["n_tokens"] < 32_768 for r in kept),
        "dropped_examples": examples,
        "dropped_frac_pct_hist": hist([d["frac"] for d in dropped]),
        "kept_with_overlap_frac_pct_hist": hist([d["frac"] for d in near]),
        "kept_with_overlap_shared_hist": hist([d["shared"] for d in near]),
        "kept_closest": sorted(near, key=lambda d: (-d["frac"], -d["shared"]))[:10],
        "dropped_all": [{k: v for k, v in d.items() if k != "_r"} for d in dropped][:2000],
        "built_seconds": round(time.time() - t0)}
    _write_json(meta, done)
    log(f"[domain] {name}: " + json.dumps({k: v for k, v in done.items() if k not in (
        "dropped_examples", "dropped_all", "kept_closest")}))
    return done


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["build"])
    ap.add_argument("pools", nargs="*", default=["gutenberg-fiction", "atticus-contracts"])
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    for p in a.pools:
        build(p, procs=a.procs, log=lambda m: print(m, flush=True))
    sys.stdout.flush()
    os._exit(0)  # HF download threads can hang interpreter exit
