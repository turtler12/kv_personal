"""Natural long documents for long-context stage 1 (and later stage 2): the units pin ``longdoc-units-v1``.

One unit = ONE whole natural document (never packed, never cut here), of one of three families:

* ``code``     one repository of ``codeparrot/github-code-clean`` @ c48d40f9, ALL 880 shards (a repo's files are
               spread over the shards; ``scripts/longdoc_code_shards.py``: Python, permissive licences, repos named
               like a DevEval project / category dropped, as the old builder), files joined by a blank line in path
               order (the ``# file: <repo>/<path>`` header of each file kept, as v1). Dropped before joining
               (:func:`code_file_drop`): files under a vendored / virtual-env / site-packages / migrations /
               generated directory, protobuf modules, and files whose first lines declare them machine-generated.
               A repository whose kept text exceeds ``max_repo_chars`` (if set; 0 / None = no cap) is dropped whole.
               NOTE: pin ``longdoc-units-v1`` (units sha c6795734...) was built BEFORE the fix of the exporter's
               special-file rebuild (``scripts/longdoc_units_export.py`` passed the raw ``--max-repo-chars 0``
               instead of the resolved cap), so the 579 code repos holding a special-token file were dropped WHOLE
               instead of losing only those files (bias away from NLP / HTML-heavy repos; the gate passes either
               way). A re-export with the fixed code adds such repos, which interleave by order_key and change the
               nested stream selection: publish it as a new pin, never rebuild v1 in place.
* ``books``    one book of PG19 (``emozilla/pg19``, the parquet mirror of ``deepmind/pg19``; train split only).
* ``dialogue`` one bound volume of the House of Commons Hansard (``biglam/hansard_speech``): column numbers
               (the ``<date><v>.<column>.<n>`` speech ids) run on across the sitting days of a volume and restart at
               1 in the next one, so a volume = a maximal run of sitting days, in date order, whose first column is
               greater than or equal to the previous day's last column (:func:`hansard_volumes`). Only volumes that
               open at column 1 are kept ("verified"); the others (a missing day, a renumbering) are counted.
               Rendered as the printed record: per day ``House of Commons`` + the date, each new heading on its own
               line, each speech ``<speaker as printed>: <text>`` (procedural text without a speaker as is).

Length (:func:`n_tokens`): the pair's OWN tokenizer, ``seq_prefix`` ids included (Mistral: ``<s>``), i.e.
``len(seq_prefix) + len(encode(text, add_special_tokens=False))``. A unit is eligible when that is at least
``L1 = min(context_max of source, receiver)`` (262,144 for Ministral-3B -> Mistral-128B). A document whose
encoding holds a special / control id (literal ``<s>``, ``[INST]``, ... in the text, which the tokenizer would read
as control tokens) is dropped; for code only the offending files are dropped (:func:`special_files`).

Sides: the generic-v1 hash split of the unit's group (repo / book / volume; :func:`side_of`, salt ``generic-v1``):
``pool`` (0) is never exported, ``selfstudy`` (1) feeds stage 2, ``stream`` (2-9) stage 1. Order: per family,
``sha256('generic-v1\\0order\\0' + uid)`` (:func:`order_key`).

Duplicates: code keeps the first repository (in :func:`order_key` order) of each project name (:func:`fork_key`:
forks of tensorflow / home-assistant / nova are one document); every family drops a unit when >= ``DUP_FRAC`` (50%)
of its sampled 13-grams (hash % ``DUP_SAMPLE`` == 0) already occur in an earlier kept unit of the family
(:func:`near_duplicates`; reprinted editions, re-uploads).

Decontamination (:func:`decontaminate`): word 13-grams (NFKC, lower case, ``[^\\W_]+`` words, as
``kvt.domain.ngram_hashes``; hashed by :func:`ngram_hashes`) of every eligible unit against every document of each
benchmark (QuALITY articles, LongBench v2 contexts, MRCR prompts, LoCoMo conversations (since 2026-10-24: pins
built before it, e.g. ``longdoc-units-v1``, were not checked against LoCoMo), RULER haystacks + contexts, QMSum
meetings, DevEval source files). Boilerplate = n-grams held by >= ``POOL_COMMON`` (10) candidate units. A unit is dropped
when, against ONE benchmark document, it shares >= ``DROP_COUNT`` (100) non-boilerplate n-grams, or >= ``DROP_FRAC``
(3%) of that document's non-boilerplate n-grams and at least ``FRAC_MIN_SHARED`` (50) of them (the refined rule's
thresholds; the floor keeps a ~100-word RULER QA paragraph from dropping a book over one shared phrase; the bench-df
boilerplate of the refined rule is not used because RULER / MRCR items repeat the same haystack text across items).
Books are also dropped on a title match with a QuALITY article (:func:`title_key`).

    python scripts/longdoc_units_export.py ...          # pod, CPU: units.jsonl + export.json
    python -m kvt.data.longdoc pin <export_dir>         # the pin data/longdoc-units-v1/ on hot disk
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["LongDoc", "book_docs", "code_docs", "decontaminate", "hansard_volumes", "n_tokens", "ngram_hashes",
           "order_key", "pin", "side_of", "title_key"]

PIN = "longdoc-units-v1"
SALT = "generic-v1"
FAMILIES = ("code", "books", "dialogue")
SIDES = ("selfstudy", "stream")
NGRAM = 13
POOL_COMMON = 10
DROP_COUNT = 100
DROP_FRAC = 0.03
FRAC_MIN_SHARED = 50      # the fraction rule needs at least this many shared n-grams (short RULER QA paragraphs)

# ------------------------------------------------------------------------------------------------- split + order


def _h(*parts: str) -> str:
    return hashlib.sha256("\0".join((SALT, *parts)).encode()).hexdigest()


def side_of(group: str) -> str:
    """'pool' (10%), 'selfstudy' (10%) or 'stream' (80%): the generic-v1 hash split of a unit's group (the old
    ``kvt.generic_data.side_of``)."""
    r = int(_h("side", group)[:8], 16) % 10
    return "pool" if r == 0 else "selfstudy" if r == 1 else "stream"


def order_key(uid: str) -> str:
    return _h("order", uid)


@dataclass
class LongDoc:
    """One natural document. ``group`` = the side-split unit (repo / book / volume); ``meta`` = family fields."""

    family: str
    source: str
    dataset: str                     # "<hf repo>@<revision>"
    uid: str
    group: str
    text: str
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def side(self) -> str:
        return side_of(self.group)

    def row(self, n_tok: int) -> dict[str, Any]:
        return {"family": self.family, "source": self.source, "dataset": self.dataset, "uid": self.uid,
                "group": self.group, "side": self.side, "n_tokens": n_tok, "n_chars": len(self.text),
                "meta": self.meta, "text": self.text}


# ------------------------------------------------------------------------------------------------- code
CODE_DROP_DIRS = frozenset({
    "vendor", "vendors", "_vendor", "vendored", "third_party", "thirdparty", "3rdparty", "external_libs",
    "venv", ".venv", "virtualenv", "virtualenvs", ".tox", "site-packages", "dist-packages", "node_modules",
    "migrations", "generated", "_generated", "autogen", "auto_generated", "autogenerated"})
CODE_DROP_NAME = re.compile(r"(_pb2|_pb2_grpc)\.py$|^(ez_setup|distribute_setup)\.py$", re.I)
GENERATED = re.compile(r"auto-?generated|automatically generated|generated by|code generator|do not edit", re.I)
GENERATED_LINES = 30


def code_file_drop(path: str, code: str) -> str | None:
    """Why a code file is dropped before joining its repository (None = kept): ``dir:<name>`` (a vendored / venv /
    site-packages / migrations / generated directory), ``name`` (protobuf modules, vendored setuptools bootstraps
    ez_setup / distribute_setup), ``generated`` (a
    machine-generated marker in a comment / docstring of the first ``GENERATED_LINES`` lines)."""
    parts = path.replace("\\", "/").split("/")
    for d in parts[:-1]:
        if d.lower() in CODE_DROP_DIRS or d.lower().endswith(".egg-info"):
            return f"dir:{d.lower()}"
    if CODE_DROP_NAME.search(parts[-1]):
        return "name"
    for line in code.splitlines()[:GENERATED_LINES]:
        s = line.strip()
        if s.startswith(("#", '"""', "'''", "*", "//")) or s.endswith(('"""', "'''")):
            if GENERATED.search(s):
                return "generated"
    return None


def _file_code(unit: Mapping[str, Any]) -> str:
    """The code of a long-units file unit (its text minus the ``# file:`` header line)."""
    t = str(unit["text"])
    return t.split("\n", 1)[1] if t.startswith("# file: ") and "\n" in t else t


def code_docs(units: Iterable[Mapping[str, Any]], dataset: str, *, max_repo_chars: int | None,
              drop_paths: Mapping[str, set[str]] | None = None) -> tuple[list[LongDoc], dict[str, Any]]:
    """One :class:`LongDoc` per repository (``group``) of the long-units code units: kept files in path order joined
    by a blank line. ``drop_paths``: extra {repo: paths} to drop (special-token files). Returns (docs in
    :func:`order_key` order, stats)."""
    by_repo: dict[str, list[Mapping[str, Any]]] = {}
    for u in units:
        if u.get("key", "code") == "code":
            by_repo.setdefault(str(u["group"]), []).append(u)
    stats: Counter = Counter()
    over_cap: dict[str, int] = {}
    out = []
    for repo, us in by_repo.items():
        kept = []
        for u in sorted(us, key=lambda u: str(u["path"])):
            why = code_file_drop(str(u["path"]), _file_code(u))
            if why is None and drop_paths and str(u["path"]) in drop_paths.get(repo, ()):
                why = "special"
            if why is not None:
                stats["files_dropped:" + why.split(":")[0]] += 1
                stats["chars_dropped:" + why.split(":")[0]] += len(str(u["text"]))
                continue
            kept.append(u)
        stats["files_kept"] += len(kept)
        if not kept:
            stats["repos_empty"] += 1
            continue
        text = "\n\n".join(str(u["text"]) for u in kept)
        if max_repo_chars and len(text) > max_repo_chars:                     # None / 0 = no cap
            over_cap[repo] = len(text)
            continue
        out.append(LongDoc("code", "github-code-clean", dataset, f"repo:{repo}", repo, text,
                           {"repo": repo, "files": len(kept), "paths": [str(u["path"]) for u in kept],
                            "licenses": sorted({str(u["license"]) for u in kept}),
                            "shards": sorted({int(u["shard"]) for u in kept if "shard" in u})}))
    out.sort(key=lambda d: order_key(d.uid))
    return out, {"repos": len(by_repo), "repos_over_cap": dict(sorted(over_cap.items(), key=lambda x: -x[1])),
                 **dict(sorted(stats.items()))}


# ------------------------------------------------------------------------------------------------- books
def book_docs(rows: Iterable[Mapping[str, Any]], dataset: str) -> list[LongDoc]:
    """One :class:`LongDoc` per PG19 book (``url`` = ``.../ebooks/<id>``; text stripped of outer whitespace)."""
    out = []
    for r in rows:
        bid = str(r["url"]).rstrip("/").rsplit("/", 1)[-1]
        uid = f"pg19:{bid}"
        out.append(LongDoc("books", "pg19", dataset, uid, uid, str(r["text"]).strip(),
                           {"title": r["short_book_title"], "publication_date": r["publication_date"],
                            "url": r["url"]}))
    if len({d.uid for d in out}) != len(out):
        raise ValueError("pg19: duplicate book ids")
    out.sort(key=lambda d: order_key(d.uid))
    return out


_WORDS = re.compile(r"[^\W_]+")


def title_key(title: str) -> str:
    """Normalised title words (NFKC, lower case, ``[^\\W_]+`` words joined by one space)."""
    return " ".join(_WORDS.findall(unicodedata.normalize("NFKC", title).lower()))


def title_match(book_title: str, titles: set[str]) -> str | None:
    """The bench title a PG19 ``short_book_title`` ("<title> by <author>") matches, else None: the normalised book
    title equals a bench title, or starts with it followed by ``by``."""
    k = title_key(book_title)
    w = k.split(" ")
    for i in range(1, len(w) + 1):
        head = " ".join(w[:i])
        if head in titles and (i == len(w) or w[i] == "by"):
            return head
    return None


# ------------------------------------------------------------------------------------------------- dialogue
_HID = re.compile(r"^uk\.org\.publicwhip/debate/(\d{4}-\d{2}-\d{2})([a-z]?)\.(\d+)\.(\d+)$")


def _day_header(date: str) -> str:
    d = dt.date.fromisoformat(date)
    return f"House of Commons\n{d.strftime('%A')} {d.day} {d.strftime('%B')} {d.year}"


def _speech_line(r: Mapping[str, Any]) -> str:
    text = str(r.get("speech") or "").strip()
    name = str(r.get("speakername") or "").strip()
    return f"{name}: {text}" if name and name.lower() != "unknown" else text


def render_day(rows: Sequence[Mapping[str, Any]]) -> str:
    """One sitting day as printed: the day header, each new heading (oral / major / minor) on its own line, each
    speech ``<speaker>: <text>``; blocks joined by a blank line. ``rows`` in (column, n) order."""
    out = [_day_header(str(rows[0]["date"]))]
    last = {"oral_heading": "", "major_heading": "", "minor_heading": ""}
    for r in rows:
        for k in ("oral_heading", "major_heading", "minor_heading"):
            v = str(r.get(k) or "").strip()
            if v and v != last[k]:
                out.append(v)
                if k != "minor_heading":
                    last["minor_heading"] = ""
            last[k] = v or last[k]
        s = _speech_line(r)
        if s:
            out.append(s)
    return "\n\n".join(out)


def hansard_volumes(rows: Iterable[Mapping[str, Any]], dataset: str) -> tuple[list[LongDoc], dict[str, Any]]:
    """Bound volumes of the Commons speeches (module doc). ``rows``: dicts with id, date, speech, speakername,
    oral_heading, major_heading, minor_heading. Returns (verified volumes in :func:`order_key` order, stats incl.
    every volume's span)."""
    days: dict[str, list[tuple[int, int, str, Mapping[str, Any]]]] = {}
    bad = 0
    for r in rows:
        m = _HID.match(str(r["id"]))
        if not m or m.group(1) != str(r["date"]):
            bad += 1
            continue
        days.setdefault(m.group(1), []).append((int(m.group(3)), int(m.group(4)), m.group(2), r))
    vols: list[dict[str, Any]] = []
    prev_last = -1
    for d in sorted(days):
        rs = sorted(days[d], key=lambda x: (x[2], x[0], x[1]))
        first, last = min(x[0] for x in rs), max(x[0] for x in rs)
        if not vols or first < prev_last:
            vols.append({"days": [], "first_col": first})
        vols[-1]["days"].append((d, [x[3] for x in rs]))
        vols[-1]["last_col"] = last
        prev_last = last
    out, spans = [], []
    for v in vols:
        start, end = v["days"][0][0], v["days"][-1][0]
        verified = v["first_col"] == 1
        spans.append({"start": start, "end": end, "days": len(v["days"]), "first_col": v["first_col"],
                      "last_col": v["last_col"], "verified": verified})
        if not verified:
            continue
        uid = f"hansard:{start}"
        text = "\n\n".join(render_day(rs) for _d, rs in v["days"])
        out.append(LongDoc("dialogue", "hansard", dataset, uid, uid, text,
                           {"start": start, "end": end, "days": len(v["days"]), "first_col": v["first_col"],
                            "last_col": v["last_col"], "speeches": sum(len(rs) for _d, rs in v["days"])}))
    out.sort(key=lambda d: order_key(d.uid))
    return out, {"rows_bad_id": bad, "days": len(days), "volumes": len(vols), "verified": len(out),
                 "unverified": [s for s in spans if not s["verified"]]}


# ------------------------------------------------------------------------------------------------- tokens
def n_tokens(encode: Callable[[str], Sequence[int]], prefix: Sequence[int], text: str,
             special: set[int] | frozenset[int] = frozenset()) -> tuple[int, list[int]]:
    """(``len(prefix) + len(encode(text))``, the sorted special ids inside the text's encoding)."""
    ids = encode(text)
    hit = sorted({int(i) for i in ids} & special) if special else []
    return len(prefix) + len(ids), hit


def special_files(texts: Mapping[str, str], strings: Sequence[str]) -> set[str]:
    """Keys of ``texts`` whose text contains any of ``strings`` (the tokenizer's special token strings)."""
    pat = re.compile("|".join(re.escape(s) for s in sorted(strings, key=len, reverse=True) if s))
    return {k for k, t in texts.items() if pat.search(t)}


# ------------------------------------------------------------------------------------------------- 13-grams
_P = np.uint64(0x9E3779B97F4A7C15)


def words(text: str) -> list[str]:
    return _WORDS.findall(unicodedata.normalize("NFKC", text).lower())


def _word_hash(w: str) -> int:
    return int.from_bytes(hashlib.blake2b(w.encode(), digest_size=8).digest(), "little")


def ngram_hashes(text: str, n: int = NGRAM) -> np.ndarray:
    """Sorted unique uint64 hashes of the word ``n``-grams of ``text`` (words as ``kvt.domain.words``): each word
    -> 64-bit blake2b, an n-gram -> the polynomial ``sum w_j * P^(n-1-j)`` mod 2^64 (stable across processes)."""
    w = words(text)
    if len(w) < n:
        return np.empty(0, dtype=np.uint64)
    vocab: dict[str, int] = {}
    idx = np.fromiter((vocab.setdefault(x, len(vocab)) for x in w), dtype=np.int64, count=len(w))
    wh = np.fromiter((_word_hash(x) for x in vocab), dtype=np.uint64, count=len(vocab))
    v = wh[idx]
    m = len(w) - n + 1
    h = np.zeros(m, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(n):
            h = h * _P + v[j:j + m]
    return np.unique(h)


@dataclass
class Bench:
    """One benchmark's n-grams: ``hashes`` sorted (with duplicates across docs), ``doc`` = the doc index of each,
    ``n_doc`` = n-grams per doc, ``ids`` = doc ids."""

    name: str
    ids: list[str]
    hashes: np.ndarray
    doc: np.ndarray
    n_doc: np.ndarray

    @classmethod
    def of(cls, name: str, docs: Sequence[tuple[str, np.ndarray]]) -> Bench:
        ids = [d for d, _ in docs]
        n_doc = np.array([len(g) for _, g in docs], dtype=np.int64)
        hs = np.concatenate([g for _, g in docs]) if docs else np.empty(0, np.uint64)
        dd = np.repeat(np.arange(len(docs), dtype=np.int64), n_doc)
        o = np.argsort(hs)                 # (the order among equal hashes is never read: doc_counts counts them)
        return cls(name, ids, hs[o], dd[o], n_doc)

    def universe(self) -> np.ndarray:
        """The sorted unique hashes (``hashes`` is sorted: one linear pass, no re-sort)."""
        h = self.hashes
        return h[np.r_[True, h[1:] != h[:-1]]] if len(h) else h

    def doc_counts(self, grams: np.ndarray) -> np.ndarray:
        """Per bench doc: how many of ``grams`` (unique) it holds."""
        lo = np.searchsorted(self.hashes, grams, "left")
        hi = np.searchsorted(self.hashes, grams, "right")
        n = hi - lo
        if not n.sum():
            return np.zeros(len(self.ids), dtype=np.int64)
        pos = np.repeat(lo, n) + (np.arange(n.sum()) - np.repeat(np.cumsum(n) - n, n))
        return np.bincount(self.doc[pos], minlength=len(self.ids))


def bench_hits(grams: np.ndarray, universe: np.ndarray) -> np.ndarray:
    """``grams`` (unique) that occur in ``universe`` (sorted unique)."""
    if not len(grams) or not len(universe):
        return np.empty(0, dtype=np.uint64)
    i = np.minimum(np.searchsorted(universe, grams), len(universe) - 1)
    return grams[universe[i] == grams]


def decontaminate(hits: Mapping[str, Mapping[str, np.ndarray]], benches: Mapping[str, Bench],
                  *, pool_common: int = POOL_COMMON, drop_count: int = DROP_COUNT,
                  drop_frac: float = DROP_FRAC, frac_min_shared: int = FRAC_MIN_SHARED) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """The 13-gram rule (module doc). ``hits[uid][bench]`` = the unit's unique n-grams that occur in that benchmark.
    Returns ({uid: drop info} of the dropped units, summary)."""
    allh = [h for per in hits.values() for h in per.values() if len(h)]
    if allh:
        u, c = np.unique(np.concatenate([np.unique(np.concatenate([h for h in per.values()]))
                                         for per in hits.values() if any(len(h) for h in per.values())]),
                         return_counts=True)
        boiler = u[c >= pool_common]
    else:
        boiler = np.empty(0, dtype=np.uint64)
    n_distinct = {b: B.n_doc - B.doc_counts(boiler) for b, B in benches.items()}
    drops: dict[str, dict[str, Any]] = {}
    worst: dict[str, dict[str, Any]] = {}
    for uid, per in hits.items():
        best: dict[str, Any] | None = None
        for b, h in per.items():
            d = np.setdiff1d(h, boiler, assume_unique=True)
            if not len(d):
                continue
            cnt = benches[b].doc_counts(d)
            frac = cnt / np.maximum(n_distinct[b], 1)
            i = int(np.argmax(frac))
            j = int(np.argmax(cnt))
            info = {"bench": b, "doc": benches[b].ids[i], "shared": int(cnt[i]), "frac": round(float(frac[i]), 5),
                    "max_shared": int(cnt[j]), "max_shared_doc": benches[b].ids[j], "bench_hits": int(len(d))}
            if best is None or (info["frac"], info["max_shared"]) > (best["frac"], best["max_shared"]):
                best = info
            if (cnt[j] >= drop_count or (frac[i] >= drop_frac and cnt[i] >= frac_min_shared)) and uid not in drops:
                drops[uid] = info
        if best is not None:
            worst[uid] = best
    top = sorted(worst.items(), key=lambda x: (-x[1]["frac"], -x[1]["max_shared"]))[:25]
    return drops, {"boilerplate_ngrams": int(len(boiler)), "units_with_hits": len(worst),
                   "dropped": len(drops), "by_bench": dict(Counter(d["bench"] for d in drops.values())),
                   "closest_kept": [{"uid": k, **v} for k, v in top if k not in drops][:10]}


# ------------------------------------------------------------------------------------------------- duplicates
DUP_SAMPLE = 32          # near-duplicate check on the 13-grams whose hash % DUP_SAMPLE == 0
DUP_FRAC = 0.5


def fork_key(repo: str) -> str:
    """The project of a repository (its name without the owner, lower case): forks share it."""
    return repo.rsplit("/", 1)[-1].lower()


def dedupe_forks(docs: Sequence[LongDoc]) -> tuple[list[LongDoc], dict[str, str]]:
    """Code docs in the given (order_key) order, keeping the first repository of each :func:`fork_key` (forks of one
    project are one natural document). Returns (kept, {dropped uid: the kept uid})."""
    first: dict[str, str] = {}
    kept, dropped = [], {}
    for d in docs:
        k = fork_key(d.group)
        if k in first:
            dropped[d.uid] = first[k]
        else:
            first[k] = d.uid
            kept.append(d)
    return kept, dropped


def gram_sample(grams: np.ndarray, every: int = DUP_SAMPLE) -> np.ndarray:
    return grams[grams % np.uint64(every) == 0]


def near_duplicates(samples: Sequence[tuple[str, np.ndarray]], frac: float = DUP_FRAC) -> dict[str, dict[str, Any]]:
    """Docs (in the given order) of which >= ``frac`` of the sampled 13-grams already occur in an earlier KEPT doc:
    {uid: {"frac", "with": the earlier kept doc sharing the most}}."""
    owner: dict[int, str] = {}
    out: dict[str, dict[str, Any]] = {}
    for uid, s in samples:
        if not len(s):
            continue
        prev = Counter(owner[h] for h in s.tolist() if h in owner)
        f = sum(prev.values()) / len(s)
        if f >= frac:
            out[uid] = {"frac": round(f, 4), "with": prev.most_common(1)[0][0]}
            continue
        for h in s.tolist():
            owner.setdefault(h, uid)
    return out


# ------------------------------------------------------------------------------------------------- pin
def encode_rows(rows: Sequence[Mapping[str, Any]]) -> bytes:
    return "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")


def check_rows(rows: Sequence[Mapping[str, Any]], l1: int) -> dict[str, Any]:
    """The pin invariants: families known, sides selfstudy / stream and equal to :func:`side_of` of the group,
    unique uids, every unit >= ``l1`` tokens, per family in :func:`order_key` order, families in FAMILIES order.
    Returns per (family, side) counts."""
    seen: set[str] = set()
    fam_idx = -1
    last = ""
    for r in rows:
        f = r["family"]
        if f not in FAMILIES or r["side"] not in SIDES or r["side"] != side_of(r["group"]):
            raise ValueError(f"{r['uid']}: family {f!r} / side {r['side']!r} not allowed or not side_of(group)")
        if r["uid"] in seen:
            raise ValueError(f"duplicate uid {r['uid']}")
        seen.add(r["uid"])
        if int(r["n_tokens"]) < l1:
            raise ValueError(f"{r['uid']}: {r['n_tokens']} tokens < L1 {l1}")
        k = FAMILIES.index(f)
        if k < fam_idx or (k == fam_idx and order_key(r["uid"]) <= last):
            raise ValueError(f"{r['uid']}: rows not in family / order_key order")
        fam_idx, last = k, order_key(r["uid"])
    return {f: dict(Counter(r["side"] for r in rows if r["family"] == f)) for f in FAMILIES}


def pin(export_dir: Path) -> Path:
    """Pin ``units.jsonl`` + ``export.json`` of ``scripts/longdoc_units_export.py`` as ``data/longdoc-units-v1/`` on
    hot disk (sha and invariants checked)."""
    from kvt.data.selfstudy_build import _write_pin
    from kvt.store.atomic import read_bytes, read_json, sha256_bytes

    payload = bytes(read_bytes(export_dir / "units.jsonl"))
    meta = read_json(export_dir / "export.json")
    assert isinstance(meta, dict)
    if sha256_bytes(payload) != meta["units_sha256"]:
        raise ValueError(f"{export_dir}: units sha differs from export.json")
    rows = [json.loads(x) for x in payload.split(b"\n") if x.strip()]
    counts = check_rows(rows, int(meta["params"]["l1"]))
    if counts != meta["per_family_side"]:
        raise ValueError(f"{export_dir}: per family / side counts {counts} != export.json {meta['per_family_side']}")
    return _write_pin(PIN, payload, "units.jsonl", meta["params"] | {"per_family_side": counts},
                      "scripts/longdoc_units_export.py (kvt/data/longdoc.py)",
                      {"stats": {k: v for k, v in meta.items() if k not in ("params", "units_sha256")}})


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kvt.data.longdoc")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pin", help="pin an export dir as data/longdoc-units-v1")
    p.add_argument("export_dir", type=Path)
    a = ap.parse_args(argv)
    if a.cmd == "pin":
        print(pin(a.export_dir))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
