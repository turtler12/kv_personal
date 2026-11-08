"""QMSum (query-focused meeting summarization), the ORIGINAL release -- instructions/1014_code_summ.md §1-§2.

Source: GitHub ``Yale-LILY/QMSum`` at commit ``83d7768c1f2b4dfeb091385d3dc7e239b8e5bb7e``, ``data/ALL/{train,val,test}``
(one JSON file per meeting: 162 / 35 / 35 meetings; 1,257 / 272 / 281 queries; MIT). Fetched ONCE (needs the network:
the commit's tarball from codeload.github.com) to ``$HF_HOME/kvt-raw/qmsum/<commit[:12]>/{train,val,test}/*.json``
with ``manifest.json`` (commit, source URL, tarball sha256, sha256 of every file, and the digest of that file list,
which must equal :data:`FILES_DIGEST`); every later load re-hashes the files it reads against the manifest.

Item (``kvt.reason`` format, thinking OFF):
  context  = the meeting transcript, ``meeting_transcripts`` rendered one turn per line as ``speaker: content``,
             VERBATIM (markup such as ``{disfmarker}`` / ``{vocalsound}`` kept) -- A prefills it;
  question = ``Answer the following query about the meeting above in about 80 words.\\nQuery: <query>`` (B, native);
  answer   = the release's reference ``answer`` (scored after generation: key-fact recall, tools/qmsum_score.py).
Queries = ``general_query_list`` + ``specific_query_list``; item ids are POSITIONAL, ``<meeting>#g<i>`` / ``#s<i>``
(one test meeting asks the same query text twice). meta: ``document`` = the meeting (bootstrap cluster,
tools/reason_ci.item_cluster), ``doc_id`` = ``qmsum-<meeting>``, ``kind`` = general / specific, ``split``.

Length rule (eval AND training): the prefill span (``kvt.taskdata.prefill_text``: chat header + transcript + blank
line) <= 28,000 Qwen3 tokens; nothing is truncated. Eval = every TEST query that passes it: 274 queries on 34 meetings
(asserted; one test meeting has 33.8k tokens). Training pool (kvt/taskdata.py ``qmsum``) = every query of the
release's train + val meetings that passes it (the release's val split is pooled into training; our val = 10% by
meeting, kvt.taskdata.choose_val_docs).

Scores (written by tools/qmsum_score.py, after generation): ONE ``.scores.jsonl`` per kvt.reason result file, in a
``_scores/`` subdirectory beside it (:func:`scores_path`; the result globs never see it). Analyzer API (the same shape as
kvt.gen_deveval.arm_scores; used by tools/gen_analyze.py and tools/generic_screen.py): :func:`arm_scores`.

    python -m kvt.gen_qmsum fetch          # once, with the network (unset HF_DATASETS_OFFLINE)
    python -m kvt.gen_qmsum stats          # counts + length percentiles (BENCHMARKS.md)
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import sys
import tarfile
import urllib.request
from functools import lru_cache
from pathlib import Path
from typing import Any

REPO = "Yale-LILY/QMSum"
COMMIT = "83d7768c1f2b4dfeb091385d3dc7e239b8e5bb7e"
SPLITS = ("train", "val", "test")
EXPECTED_MEETINGS = {"train": 162, "val": 35, "test": 35}
EXPECTED_QUERIES = {"train": 1257, "val": 272, "test": 281}
# sha256 of the sorted lines "<split>/<meeting>.json\t<sha256 of the file>\n" over all 232 files of the commit
FILES_DIGEST = "97041251e44ffbc6945786e2de48cd22bb3dd0b8ea591ed8d015fa199117634c"
MAX_PREFILL_TOKENS = 28_000
EVAL_N, EVAL_MEETINGS = 274, 34
MAX_NEW = 512          # first-pass budget (thinking off); out-of-budget items are re-run at RETRY_MAX_NEW
RETRY_MAX_NEW = 1024
QUESTION = "Answer the following query about the meeting above in about 80 words.\nQuery: {query}"
ORDER_SALT = "qmsum-v1"


def raw_dir() -> Path:
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return root / "kvt-raw" / "qmsum" / COMMIT[:12]


def _files_digest(files: dict[str, str]) -> str:
    return hashlib.sha256("".join(f"{k}\t{files[k]}\n" for k in sorted(files)).encode()).hexdigest()


def fetch(force: bool = False) -> Path:
    """Download the commit's tarball once, keep ``data/ALL/{train,val,test}/*.json``, write the manifest."""
    out = raw_dir()
    if (out / "manifest.json").exists() and not force:
        return out
    url = f"https://codeload.github.com/{REPO}/tar.gz/{COMMIT}"
    with urllib.request.urlopen(url, timeout=600) as r:
        blob = r.read()
    files: dict[str, str] = {}
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tf:
        for m in tf.getmembers():
            parts = m.name.split("/")
            # <QMSum-commit>/data/ALL/<split>/<meeting>.json
            if not m.isfile() or len(parts) != 5 or parts[1:3] != ["data", "ALL"] or parts[3] not in SPLITS \
                    or not parts[4].endswith(".json") or "/" in parts[4] or parts[4].startswith("."):
                continue
            data = tf.extractfile(m).read()
            dest = out / parts[3] / parts[4]
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            files[f"{parts[3]}/{parts[4]}"] = hashlib.sha256(data).hexdigest()
    digest = _files_digest(files)
    if digest != FILES_DIGEST:
        raise RuntimeError(f"QMSum @ {COMMIT[:12]}: files digest {digest} != pinned {FILES_DIGEST}")
    man = {"repo": REPO, "commit": COMMIT, "source": url, "tarball_sha256": hashlib.sha256(blob).hexdigest(),
           "files": files, "files_digest": digest}
    (out / "manifest.json").write_text(json.dumps(man, indent=1, sort_keys=True) + "\n")
    print(f"[qmsum] fetched {len(files)} meeting files -> {out}", flush=True)
    return out


@lru_cache(maxsize=1)
def manifest() -> dict[str, Any]:
    path = raw_dir() / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run `python -m kvt.gen_qmsum fetch` once (needs the network)")
    man = json.loads(path.read_text())
    if man.get("commit") != COMMIT or _files_digest(man["files"]) != FILES_DIGEST:
        raise RuntimeError(f"{path}: not the pinned QMSum release ({COMMIT[:12]}, digest {FILES_DIGEST[:12]})")
    return man


@lru_cache(maxsize=None)
def meetings(split: str) -> tuple[tuple[str, dict], ...]:
    """(meeting name, record) of one release split, sorted by name; every file is checked against the manifest."""
    if split not in SPLITS:
        raise ValueError(f"split must be one of {SPLITS}, not {split!r}")
    man = manifest()
    out = []
    for key in sorted(k for k in man["files"] if k.split("/")[0] == split):
        data = (raw_dir() / key).read_bytes()
        if hashlib.sha256(data).hexdigest() != man["files"][key]:
            raise RuntimeError(f"{raw_dir() / key}: sha256 differs from the manifest")
        out.append((key.split("/")[1].removesuffix(".json"), json.loads(data)))
    if len(out) != EXPECTED_MEETINGS[split]:
        raise RuntimeError(f"QMSum {split}: {len(out)} meetings, expected {EXPECTED_MEETINGS[split]}")
    return tuple(out)


def transcript(rec: dict) -> str:
    """The meeting as ``speaker: content`` lines, verbatim."""
    return "\n".join(f"{t['speaker']}: {t['content']}" for t in rec["meeting_transcripts"])


def question(query: str) -> str:
    return QUESTION.format(query=query.strip())


def items(split: str) -> list[Any]:
    """Every query of a release split as a ReasonItem (no length rule), meetings in name order, general then specific
    queries in release order."""
    from .reason import ReasonItem

    out = []
    for name, rec in meetings(split):
        ctx = transcript(rec)
        for kind, tag in (("general", "g"), ("specific", "s")):
            for i, q in enumerate(rec[f"{kind}_query_list"]):
                out.append(ReasonItem(id=f"{name}#{tag}{i}", context=ctx, question=question(q["query"]),
                                      answer=q["answer"],
                                      meta={"document": name, "doc_id": f"qmsum-{name}", "kind": kind, "split": split,
                                            "query": q["query"]}))
    if len(out) != EXPECTED_QUERIES[split]:
        raise RuntimeError(f"QMSum {split}: {len(out)} queries, expected {EXPECTED_QUERIES[split]}")
    return out


@lru_cache(maxsize=1)
def _count() -> Any:
    from .registry import load_tokenizer

    tok = load_tokenizer("1.7B")  # every Qwen3 size shares this tokenizer
    return lambda text: len(tok.encode(text, add_special_tokens=False))


@lru_cache(maxsize=None)
def prefill_tokens(split: str) -> dict[str, int]:
    """Meeting -> tokens of its prefill span (kvt.taskdata.prefill_text)."""
    from .taskdata import prefill_text

    count = _count()
    return {name: count(prefill_text(transcript(rec))) for name, rec in meetings(split)}


def fits(split: str) -> list[Any]:
    """Items of ``split`` whose prefill span is <= MAX_PREFILL_TOKENS."""
    tokens = prefill_tokens(split)
    return [it for it in items(split) if tokens[it.meta["document"]] <= MAX_PREFILL_TOKENS]


def _order(item_id: str) -> str:
    return hashlib.sha256(f"{ORDER_SALT}\0{item_id}".encode()).hexdigest()


@lru_cache(maxsize=1)
def _eval_items() -> tuple[Any, ...]:
    out = sorted(fits("test"), key=lambda it: _order(it.id))
    n_meet = len({it.meta["document"] for it in out})
    if (len(out), n_meet) != (EVAL_N, EVAL_MEETINGS):
        raise RuntimeError(f"QMSum eval: {len(out)} queries / {n_meet} meetings pass the length rule; the canonical "
                           f"set is {EVAL_N} / {EVAL_MEETINGS}")
    if len({it.id for it in out}) != len(out):
        raise RuntimeError("QMSum eval: duplicate item ids")
    return tuple(out)


def eval_items() -> list[Any]:
    """The canonical eval set: every test query that passes the length rule (274 / 34 meetings), in a fixed hash order
    of the item ids (sha256("qmsum-v1\\0" + id))."""
    return list(_eval_items())


def span_context(rec: dict, spans: list) -> str:
    """The annotated relevant turns of one query (QMSum ``relevant_text_span``: [[start, end], ...] turn indices,
    inclusive), each turn rendered as in :func:`transcript` (``speaker: content``), in transcript order, deduplicated."""
    turns = rec["meeting_transcripts"]
    keep = sorted({i for s0, e0 in spans for i in range(int(s0), int(e0) + 1) if 0 <= i < len(turns)})
    return "\n".join(f"{turns[i]['speaker']}: {turns[i]['content']}" for i in keep)


@lru_cache(maxsize=1)
def _span_items() -> tuple[Any, ...]:
    from .reason import ReasonItem

    recs = dict(meetings("test"))
    out = []
    for it in eval_items():
        if it.meta["kind"] != "specific":
            continue
        name, tag = it.id.split("#")
        q = recs[name]["specific_query_list"][int(tag[1:])]
        ctx = span_context(recs[name], q["relevant_text_span"])
        out.append(ReasonItem(id=it.id, context=ctx, question=it.question, answer=it.answer,
                              meta={**it.meta, "context": "relevant_text_span"}))
    return tuple(out)


def span_items() -> list[Any]:
    """1015 diagnostic ``qmsum_span``: the eval's SPECIFIC queries (same ids, questions, references, key facts) with the
    context = only the annotated relevant transcript turns (not the whole meeting)."""
    return list(_span_items())


def task_candidates() -> list[Any]:
    """The task-training pool before kvt.taskdata.split_items (which applies the eval-overlap check, the length rule
    and the split by meeting): every query of the release's train + val meetings."""
    return items("train") + items("val")


# ------------------------------------------------------------------------------------------------ scores (analyzers)
def sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def scores_path(result: Path) -> Path:
    """``<dir>/_scores/<result>.scores.jsonl`` (a subdirectory: the result globs ``<dir>/*.jsonl`` -- reason_ci.discover,
    task_stage2.trace_file -- never see a scores file)."""
    return Path(result).parent / "_scores" / (Path(result).name.removesuffix(".jsonl") + ".scores.jsonl")


def read_score_rows(path: Path) -> dict[str, dict]:
    """Score rows by item id (a later row supersedes an earlier one: a re-judged missing row is appended)."""
    if not path.exists():
        return {}
    out = {}
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if "id" in r:
            out[r["id"]] = r
    return out


def load_scores(result: Path, rows: dict[str, dict]) -> dict[str, dict]:
    """{item id: score row} of ``result``'s scores file, only for items whose stored generated text has the same
    sha256 as ``rows[id]["text"]`` (a re-generated row never matches a stale score). ``score`` = key-fact recall in
    [0, 1], or None (judgment missing)."""
    sc = read_score_rows(scores_path(result))
    return {i: r for i, r in sc.items() if i in rows and r.get("text_sha256") == sha256_text(rows[i]["text"])}


def arm_scores(first: Path, retry: Path | None = None, ids: list[str] | None = None, bench: str = "qmsum"
               ) -> dict[str, dict]:
    """Analyzer API (as kvt.gen_deveval.arm_scores): per item of an arm, the first pass + budget retry merged with
    ``kvt.reason.merge_retry``; each row (the merged kvt.reason row) gets ``score`` (the recall of the file the row
    came from), ``first_score``, ``rougeL``, ``words``, ``zero_reason`` (looped / out_of_budget / empty -> 0),
    ``supported``. An item without a score, or whose judgment is missing, raises KeyError (score / re-judge first);
    ``ids`` restricts (and requires) the items."""
    from . import reason_benches  # noqa: F401
    from .reason import REASON_BENCHES, merge_retry, read_results

    bench = REASON_BENCHES[bench]  # "qmsum" (eval) or "qmsum_task_val" (1015 val selection)
    items = {it.id: it for it in bench.load()}
    a = {i: r for i, r in read_results(Path(first), bench, items).items() if i in items}
    has_retry = retry is not None and Path(retry).exists()
    b = {i: r for i, r in read_results(Path(retry), bench, items).items() if i in items} if has_retry else {}
    sa = load_scores(Path(first), a)
    sb = load_scores(Path(retry), b) if has_retry else {}
    want = set(ids) if ids is not None else None
    out = {}
    for i, r in merge_retry(a, b).items():
        if want is not None and i not in want:
            continue
        s = (sb if r["retried"] else sa).get(i)
        if s is None or s.get("score") is None:
            raise KeyError(f"{first}: item {i} is {'not scored' if s is None else 'missing its judgment'} "
                           "(python tools/qmsum_score.py judge ...)")
        out[i] = {**r, "score": float(s["score"]), "first_score": (sa.get(i) or {}).get("score"),
                  **{k: s.get(k) for k in ("rougeL", "words", "zero_reason", "supported", "n_facts")}}
    if want is not None and len(out) != len(want):
        missing = sorted(want - set(out))
        raise KeyError(f"{first}: {len(missing)} requested items have no row, e.g. {missing[:3]}")
    return out


def _pct(xs: list[int], q: float) -> int:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * (len(xs) - 1) + 0.5))]


def stats() -> dict[str, Any]:
    out: dict[str, Any] = {"commit": COMMIT, "files_digest": FILES_DIGEST}
    for split in SPLITS:
        tok = prefill_tokens(split)
        its = items(split)
        ok = fits(split)
        out[split] = {"meetings": len(tok), "queries": len(its), "queries_fit": len(ok),
                      "meetings_fit": len({it.meta["document"] for it in ok}),
                      "too_long": {m: t for m, t in tok.items() if t > MAX_PREFILL_TOKENS},
                      "prefill_tokens_min_p10_p50_p90_max": [_pct(list(tok.values()), q)
                                                             for q in (0, .1, .5, .9, 1.0)]}
    ev = eval_items()
    tok = prefill_tokens("test")
    lens = [tok[it.meta["document"]] for it in ev]
    out["eval"] = {"n": len(ev), "meetings": len({it.meta["document"] for it in ev}),
                   "general": sum(it.meta["kind"] == "general" for it in ev),
                   "prefill_tokens_items_min_p50_max": [min(lens), _pct(lens, .5), max(lens)]}
    return out


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    cmd = argv[0] if argv else "stats"
    if cmd == "fetch":
        fetch(force=bool(os.environ.get("KVT_QMSUM_FORCE")))
        return 0
    if cmd == "stats":
        print(json.dumps(stats(), indent=1))
        return 0
    raise SystemExit("usage: python -m kvt.gen_qmsum fetch|stats")


if __name__ == "__main__":
    import importlib

    raise SystemExit(importlib.import_module("kvt.gen_qmsum").main())
