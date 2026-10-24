"""Real multi-turn chats, the 6th generic family ``multichat`` of stage 1 (``configs/pools/generic-mix-v3.toml``) and
stage 2 (``generic-selfstudy-v3-*``): the units pin ``wildchat-multichat-units-v2`` and the stage-2 row rule.

**Source** (pinned revision, :data:`SOURCES`): WildChat-4.8M only, its non-toxic release (user decisions 2026-10-24:
WildChat only). The source models' (GPT-3.5 / 4 / 4o / 4.1 / o1) assistant turns are kept as the history's assistant turns (that
diversity is wanted); no turn carries reasoning.

**Filters** (in this order; every count is in the pin's provenance; "user" = user decision, "agent" = agent default,
open for review, docs/CANONICAL_RECIPE.md decision log). Fast builds (units builder version 2, docs/DATA.md "Fast data
builds"; same kept set): an arrow prefilter applies 1 (turn count), 2 (the language field), 3 (toxic) and 6 to the
parquet columns before any row becomes Python, and 8 / 8b run before the 13-gram check 7 (cheapest first):

1. shape: the turns alternate user / assistant, opening with a user turn and closing with an assistant turn, and there
   are >= 2 user turns (user);
2. English: the dataset's conversation language field is ``English`` (user) and at most :data:`NONLATIN_MAX` of the
   letters are outside Latin script (agent: WildChat's field is the most frequent per-turn language, so a chat of
   pasted English code with Arabic prose is "English");
3. moderation: no turn flagged by ``openai_moderation`` (user); WildChat: also ``toxic`` false (its card);
   ``redacted`` conversations (PII anonymised by the dataset authors) are kept;
4. no empty message (user);
5. not an AutoGPT agent-loop log (WildChat's first user message opens with :data:`AUTOGPT_PREFIX`; agent);
6. at least :data:`MIN_CHARS` chars in all (agent: the pin holds the long chats the family draws from);
7. not degenerate (user 2026-10-24): the whole chat's unique word-13-gram ratio (unique / all 13-grams) >= 0.5, and
   less than half of its longest message's 13-grams occur in its other messages (no echo of the transcript);
8. not one big paste: the longest message holds at most :data:`LONGEST_SHARE` of the chat's chars (agent);
8b. not junk: at most :data:`LONG_WORD_MAX` of the chars sit in whitespace-free runs longer than :data:`LONG_WORD`
   chars (agent: digit expansions, base64, ``\\uXXXX``-escaped JSON; the word 13-grams of filter 7 cannot see them);
9. 13-gram decontamination (``kvt.data.longdoc.decontaminate``: the refined rule) against the items of EVERY bench of
   ``kvt.evals.benches`` (MRCR, RULER, QuALITY, LongBench v2, DevEval, MATH-500, ZebraLogic, ARC, ...) and LoCoMo
   (pin ``eval-locomo-v1``) (user);
10. duplicates: one conversation per first-user-message (sha256 of the stripped text), the longest kept, across AND
    within sources (agent: this also removes regenerated / continued copies of one session that would
    otherwise sit on both sides of the stage-1 / stage-2 split).

Pins: ``wildchat-multichat-units-v1`` = filters 1-10 WITHOUT 8b (the units of the v3 pools / prompt sets, sha256
e0d912ab...); ``wildchat-multichat-units-v2`` = with 8b (:data:`PIN`, for a later v4 round).

A conversation whose text encodes to special tokens of a build's tokenizer is dropped at build time (the pool's /
builder's existing ``plain_problems`` rule). Rows: ``{key, uid, group, source, model, license, messages, chars,
user_turns, redacted}`` (``uid`` = ``wildchat:<first turn_identifier>``), in
``sha256(SALT \\0 order \\0 uid)`` order.

**Stage 1** (``kvt.data.pool``): one conversation = one doc, rendered as the BUILD model's whole multi-turn chat
(``kvt.models.chat.unit_text``: the thinking-off opener + every turn, no generation prompt), the LONGEST
conversations by that build's token count first (user); then the pool's own rule (a doc reaches ``doc_tokens``; a doc
over ``max_chars`` is cut at a space).

**Stage 2** (:func:`stage2_rows`): ``n`` rows from conversations disjoint (by uid) from the pair's stage-1 pool. A row
= a cut of one conversation: history = its first ``k`` exchanges (real turns, the mapped prefix incl. markers), the
final native user turn = the conversation's own next user message (``followup``) or a refer-back question about an
earlier user turn (``refer``: :data:`REFER_TEMPLATES`, user turn ``j`` uniform over the history's), half each.
Lengths: the history's tokens (as the receiver renders it before a new user turn) fall into :data:`BINS`, the rows
spread evenly over the bins; at most :data:`MAX_ROWS_PER_CONV` rows per conversation (one per bin), the whole prompt
<= the builder's budget (context_len - answers_cap). Supervision = the receiver's own answer (the answers step).
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import multiprocessing as mp
import random
import re
import time
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

__all__ = ["BINS", "REFER_TEMPLATES", "SOURCES", "degeneracy", "filter_conv", "ordinal", "pin_units",
           "stage2_rows"]

PIN = "wildchat-multichat-units-v2"
SALT = "multichat-v1"
SOURCES: dict[str, dict[str, str]] = {
    "wildchat-4.8m": {"repo": "allenai/WildChat-4.8M", "revision": "c827c6df8fcf008219ffaffa4d1dd77491099367",
                      "files": "data/*.parquet", "license": "ODC-BY"},
}
LOCOMO_PIN, LOCOMO_FILE = "eval-locomo-v1", "locomo/3eb6f2c585f5/locomo10.json"
MIN_CHARS = 16_000
NONLATIN_MAX = 0.05
REP_MIN = 0.5
ECHO_MAX = 0.5
LONGEST_SHARE = 0.5
AUTOGPT_PREFIX = "CONSTRAINTS:"
LONG_WORD, LONG_WORD_MAX = 50, 0.1

BINS: tuple[tuple[int, int], ...] = ((128, 2_048), (2_048, 4_096), (4_096, 8_192), (8_192, 16_384), (16_384, 1 << 30))
"""History-token bins of the stage-2 rows (the history as the receiver renders it before a new user turn, without
the opener); the last bin ends at the builder's budget."""
MAX_ROWS_PER_CONV = 3
REFER_TEMPLATES: tuple[tuple[str, str], ...] = (
    ("repeat", "Repeat your answer to my {nth} message word for word."),
    ("quote", "Quote the first two sentences of your answer to my {nth} message exactly."),
    ("summarize", "Summarize your answer to my {nth} message in a few sentences."),
    ("continue", "Continue your answer to my {nth} message from where it ended."),
    ("asked", "What did I ask in my {nth} message? Restate it as closely as you can."),
)
"""The refer-back final turns (``{nth}`` = :func:`ordinal` of the user turn referred to, counted from 1)."""


def _h(*parts: str) -> str:
    return hashlib.sha256("\0".join((SALT, *parts)).encode("utf-8", "surrogatepass")).hexdigest()


def ordinal(n: int) -> str:
    """1st, 2nd, 3rd, 4th, ..., 11th, 12th, 13th, 21st, ..."""
    suf = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suf}"


# ------------------------------------------------------------------------------------------------- filters
def nonlatin_share(text: str) -> float:
    """Share of the letters of ``text`` outside Latin script (code point > U+024F)."""
    letters = [c for c in text if c.isalpha()]
    return sum(ord(c) > 0x24F for c in letters) / max(1, len(letters))


def degeneracy(messages: Sequence[Mapping[str, str]]) -> tuple[float, float]:
    """(the chat's unique word-13-gram ratio, the share of its longest message's 13-grams that occur in its other
    messages) -- filter 7 (module doc)."""
    from kvt.data import longdoc as LD

    text = "\n\n".join(m["content"] for m in messages)
    rep = len(LD.ngram_hashes(text)) / max(1, len(LD.words(text)) - (LD.NGRAM - 1))
    big = max(range(len(messages)), key=lambda i: len(messages[i]["content"]))
    gb = LD.ngram_hashes(messages[big]["content"])
    others = [LD.ngram_hashes(m["content"]) for i, m in enumerate(messages) if i != big]
    others = [g for g in others if len(g)]
    if not len(gb) or not others:
        return rep, 0.0
    return rep, float(np.isin(gb, np.unique(np.concatenate(others))).mean())


def filter_conv(messages: Sequence[Mapping[str, str]], *, language: str, flagged: bool) -> str | None:
    """The first filter of 1-8b (module doc) that drops a conversation, or None (kept). Cheapest first (fast
    builds, units builder version 2): 8 and 8b run before the 13-gram degeneracy check 7 (same kept set; a chat
    failing several is counted under the first in this order)."""
    roles = [m["role"] for m in messages]
    if (len(roles) < 4 or len(roles) % 2 or roles[0::2] != ["user"] * (len(roles) // 2)
            or roles[1::2] != ["assistant"] * (len(roles) // 2)):
        return "shape"
    text = "".join(m["content"] for m in messages)
    if language != "English" or nonlatin_share(text) > NONLATIN_MAX:
        return "language"
    if flagged:
        return "moderation"
    if any(not m["content"].strip() for m in messages):
        return "empty_message"
    if messages[0]["content"].lstrip().startswith(AUTOGPT_PREFIX):
        return "autogpt"
    if len(text) < MIN_CHARS:
        return "short"
    if max(len(m["content"]) for m in messages) > LONGEST_SHARE * len(text):
        return "one_paste"
    if sum(len(w) for w in text.split() if len(w) > LONG_WORD) > LONG_WORD_MAX * len(text):
        return "junk"
    rep, echo = degeneracy(messages)
    if rep < REP_MIN or echo >= ECHO_MAX:
        return "degenerate"
    return None


def prefilter(tbl: Any) -> tuple[np.ndarray, Counter[str]]:
    """(keep mask, drop counts) of a WildChat parquet table by the filters that need no Python rows (fast builds:
    arrow columns): shape by turn count (>= 4, even), the language field, the toxic flag, total chars >=
    :data:`MIN_CHARS`. Every row it drops :func:`filter_conv` drops too (counted under the first failing of these four,
    in this order); the survivors still go through :func:`filter_conv`."""
    import pyarrow.compute as pc

    conv = tbl.column("conversation").combine_chunks()
    turns = pc.list_value_length(conv).fill_null(0).to_numpy(zero_copy_only=False)
    lens = pc.utf8_length(pc.struct_field(pc.list_flatten(conv), "content")).fill_null(0)
    chars = np.bincount(pc.list_parent_indices(conv).to_numpy(zero_copy_only=False),
                        weights=lens.to_numpy(zero_copy_only=False), minlength=len(conv))
    fails = [("shape", (turns < 4) | (turns % 2 == 1)),
             ("language", ~pc.fill_null(pc.equal(tbl.column("language"), "English"), False).to_numpy(
                 zero_copy_only=False)),
             ("moderation", pc.fill_null(tbl.column("toxic"), False).to_numpy(zero_copy_only=False).astype(bool)),
             ("short", chars < MIN_CHARS)]
    keep = np.ones(len(conv), dtype=bool)
    cnt: Counter[str] = Counter()
    for why, bad in fails:
        cnt[why] += int((keep & bad).sum())
        keep &= ~bad
    return keep, cnt


# ------------------------------------------------------------------------------------------------- the units pin
_UNIV: dict[str, np.ndarray] = {}


def _bench_texts(b: str) -> list[tuple[str, str]]:
    """(item id, the item's text: every string field, option, gold and history message) of one bench's eval items."""
    from kvt.config.load import load_globals
    from kvt.evals.benches import bench

    out = []
    for r in bench(b)._load_eval(load_globals()):
        texts = [str(v) for v in r.fields.values() if isinstance(v, str)] + [str(o) for o in r.options] \
            + ([r.gold] if isinstance(r.gold, str) else []) + [m.content for m in r.history]
        out.append((r.id, "\n".join(texts)))
    return out


def eval_benches(jobs: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    """({bench: longdoc.Bench} of every bench's eval items + LoCoMo's conversations and QA, provenance). Fast builds:
    the benches load in ``jobs`` forked workers, then every item's 13-grams are hashed in workers (default
    ``min(cores, 32)``)."""
    from kvt.data import longdoc as LD
    from kvt.data.fastbuild import pmap
    from kvt.evals.benches import names
    from kvt.store.atomic import read_json

    bs = list(names())
    texts = dict(zip(bs, pmap(_bench_texts, bs, jobs, min_per_job=1), strict=True))
    flat = [t for b in bs for _i, t in texts[b]]
    grams = iter(pmap(LD.ngram_hashes, flat, jobs))
    out = {b: LD.Bench.of(b, [(i, next(grams)) for i, _t in texts[b]]) for b in bs}
    prov: dict[str, Any] = {b: len(texts[b]) for b in bs}
    from kvt import paths

    man = read_json(paths.hot(paths.data_manifest_rel(LOCOMO_PIN)))
    f = next(x for x in man["files"] if x["path"] == LOCOMO_FILE)
    raw = (paths.hot(paths.data_rel(LOCOMO_PIN)) / LOCOMO_FILE).read_bytes()
    if hashlib.sha256(raw).hexdigest() != f["sha256"]:
        raise ValueError(f"{LOCOMO_PIN}/{LOCOMO_FILE}: sha256 differs from its manifest")
    docs = []
    for i, s in enumerate(json.loads(raw)):
        c = s["conversation"]
        keys = sorted((k for k in c if re.fullmatch(r"session_\d+", k)), key=lambda k: int(k.split("_")[1]))
        texts = [f"{t.get('speaker', '')}: {t.get('text', '')}" for k in keys for t in c[k]]
        texts += [f"{q.get('question', '')} {q.get('answer', q.get('adversarial_answer', ''))}" for q in s.get("qa", [])]
        docs.append((str(s.get("sample_id", i)), LD.ngram_hashes("\n".join(texts))))
    out["locomo"] = LD.Bench.of("locomo", docs)
    prov["locomo"] = {"pin": LOCOMO_PIN, "file": LOCOMO_FILE, "sha256": f["sha256"], "conversations": len(docs)}
    return out, prov


def _read_file(args: tuple[str, str]) -> tuple[str, str, Counter[str], list[dict[str, Any]], dict[str, Any]]:
    """One parquet file of ``source``: (source, file, filter counts, kept candidates with their bench hits, file info)."""
    from kvt.data import longdoc as LD

    src, f = args
    import pyarrow.parquet as pq

    cols = ["conversation_hash", "model", "conversation", "language", "openai_moderation", "toxic", "redacted"]
    tbl = pq.read_table(f, columns=cols)
    keep, cnt = prefilter(tbl)                 # cheap columns first: Python rows only for the survivors
    cnt["read"] += len(keep)
    out = []
    for row in tbl.filter(keep).to_pylist():
        msgs = [{"role": str(m["role"]), "content": m["content"] or ""} for m in row["conversation"]]
        flagged = bool(row["toxic"]) or any((x or {}).get("flagged") for x in row["openai_moderation"])
        why = filter_conv(msgs, language=str(row["language"]), flagged=flagged)
        if why is not None:
            cnt[why] += 1
            continue
        cnt["kept"] += 1
        uid = f"wildchat:{row['conversation'][0]['turn_identifier']}"
        g = LD.ngram_hashes("\n\n".join(m["content"] for m in msgs))
        hits = {b: h for b, u in _UNIV.items() if len(h := LD.bench_hits(g, u))}
        users = [m["content"] for m in msgs if m["role"] == "user"]
        out.append({"key": "multichat", "uid": uid, "group": uid, "source": src, "model": str(row["model"]),
                    "license": SOURCES[src]["license"], "messages": msgs, "chars": sum(len(m["content"]) for m in msgs),
                    "user_turns": len(users), "redacted": bool(row["redacted"]),
                    "_first": hashlib.sha256(users[0].strip().encode("utf-8", "surrogatepass")).hexdigest(),
                    "_hits": hits})
    data = Path(f).read_bytes()
    return src, f, cnt, out, {"file": Path(f).name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


UNITS_BUILDER_VERSION = 2
"""1 = every row converted to Python, filters in module-doc order (pins v1 / v2); 2 = arrow prefilter + cheapest
filters first (same units), optional ``max_units`` quota."""
QUOTA_MARGIN = 1.25
"""``max_units``: files are read until the filtered candidates reach ``QUOTA_MARGIN x max_units`` (decontamination and
the duplicate rule drop ~7%), then the pin keeps its first ``max_units`` units."""


def pin_units(raw: Mapping[str, Path], *, jobs: int | None = None, max_units: int | None = None, pin: str = PIN,
              log: Callable[[str], None] = print) -> dict[str, Any]:
    """Build ``data/<pin>/`` (default :data:`PIN`) on hot disk from the local snapshots ``raw[source]`` of
    :data:`SOURCES` (``huggingface_hub.snapshot_download(repo, revision=...)`` dirs). Returns the manifest's stats.
    ``jobs`` = file workers (default ``min(cores, 32)``). ``max_units`` (fast builds; a NEW pin, the v1 / v2 pins
    hold every unit): the parquet files in ``sha256(SALT \\0 'file' \\0 source \\0 name)`` order, read until the
    filtered candidates reach ``QUOTA_MARGIN x max_units`` (early exit), and the pin = the first ``max_units`` units
    in pin order of those read."""
    from kvt import paths
    from kvt.data import longdoc as LD
    from kvt.data.fastbuild import default_jobs
    from kvt.store.atomic import sha256_bytes, write_bytes_atomic, write_json_atomic

    t0 = time.time()
    if set(raw) != set(SOURCES):
        raise ValueError(f"pin_units: need a snapshot dir for each of {sorted(SOURCES)}")
    benches, bprov = eval_benches(jobs)
    _UNIV.clear()
    _UNIV.update({b: B.universe() for b, B in benches.items()})
    log(f"[multichat] {len(benches)} benches ({time.time() - t0:.0f}s)")
    work = [(s, f) for s in SOURCES for f in sorted(glob.glob(str(Path(raw[s]) / SOURCES[s]["files"])))]
    if not all(any(s == w[0] for w in work) for s in SOURCES):
        raise FileNotFoundError(f"pin_units: no parquet files under {dict(raw)}")
    if max_units is not None:
        work.sort(key=lambda w: _h("file", w[0], Path(w[1]).name))
    counts: dict[str, Counter[str]] = {s: Counter() for s in SOURCES}
    files: dict[str, list[dict[str, Any]]] = {s: [] for s in SOURCES}
    cands: list[dict[str, Any]] = []
    with mp.get_context("fork").Pool(min(jobs or default_jobs(), len(work))) as pool:
        it = pool.imap_unordered(_read_file, work) if max_units is None else pool.imap(_read_file, work)
        for src, _f, cnt, rows, info in it:      # (quota: in file order, so the files read are deterministic)
            counts[src].update(cnt)
            files[src].append(info)
            cands += rows
            if max_units is not None and len(cands) >= QUOTA_MARGIN * max_units:
                break                            # early exit: the pool's other workers are terminated
    n_read = sum(len(v) for v in files.values())
    log(f"[multichat] read {n_read} of {len(work)} files: {sum(c['kept'] for c in counts.values()):,} kept "
        f"({time.time() - t0:.0f}s)")
    if len({c["uid"] for c in cands}) != len(cands):
        raise AssertionError("multichat: duplicate uids")
    drops, dsumm = LD.decontaminate({c["uid"]: c["_hits"] for c in cands if c["_hits"]}, benches)
    for c in cands:
        if c["uid"] in drops:
            counts[c["source"]]["decontam"] += 1
    cands = [c for c in cands if c["uid"] not in drops]
    best: dict[str, dict[str, Any]] = {}
    for c in sorted(cands, key=lambda c: (list(SOURCES).index(c["source"]), c["uid"])):
        b = best.get(c["_first"])
        if b is None or c["chars"] > b["chars"]:
            best[c["_first"]] = c
    kept = {id(c) for c in best.values()}
    for c in cands:
        if id(c) not in kept:
            counts[c["source"]]["duplicate_first_user"] += 1
    rows = sorted(best.values(), key=lambda c: _h("order", c["uid"]))[:max_units]
    for c in rows:
        del c["_first"], c["_hits"]
    payload = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in rows).encode("utf-8")
    per = {s: {**dict(counts[s]), "units": sum(c["source"] == s for c in rows)} for s in SOURCES}
    prov = {"sources": {s: {**SOURCES[s], "parquet": sorted(files[s], key=lambda x: x["file"])} for s in SOURCES},
            "filters": FILTER_RULES, "order": f"sha256('{SALT}\\0order\\0' + uid)",
            "fields": "key, uid (wildchat:<first turn_identifier>), group (= uid), source, "
                      "model, license, messages [{role, content}], chars, user_turns, redacted",
            "decontam": {"rule": "kvt.data.longdoc.decontaminate (pool common 10, drop count 100, drop frac 0.03 with "
                                 ">= 50 shared)", "benches": bprov, **dsumm}, "counts": per,
            "builder_version": UNITS_BUILDER_VERSION,
            "filter_order": "arrow prefilter (shape by turn count, language field, toxic, chars), then filter_conv "
                            "(cheapest first: one_paste and junk before degenerate); counts under the first failing",
            **({} if max_units is None else {"quota": {
                "max_units": max_units, "files_read": n_read, "files_total": len(work), "margin": QUOTA_MARGIN,
                "rule": f"parquet files in sha256('{SALT}\\0file\\0' + source + '\\0' + file name) order, read "
                        f"until the filtered candidates reach {QUOTA_MARGIN} x max_units; the first max_units units "
                        "in pin order"}})}
    base = paths.hot(paths.data_rel(pin))
    write_bytes_atomic(base / "units.jsonl", payload)
    stats = {"units": len(rows), "by_source": dict(Counter(c["source"] for c in rows)),
             "built_seconds": round(time.time() - t0)}
    write_json_atomic(base / "MANIFEST.json", {
        "pin": pin, "files": [{"path": "units.jsonl", "size": len(payload), "sha256": sha256_bytes(payload)}],
        "source": "python -m kvt.data.multichat pin-units (kvt/data/multichat.py)", "provenance": prov,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "stats": stats})
    log(f"[multichat] {pin}: {len(rows):,} units, sha256 {sha256_bytes(payload)} ({time.time() - t0:.0f}s)")
    return {"pin": pin, "sha256": sha256_bytes(payload), **stats, "counts": per}


FILTER_RULES = {
    "shape": "turns alternate user / assistant, open with a user turn, close with an assistant turn, >= 2 user turns",
    "language": f"the conversation's language field is English and <= {NONLATIN_MAX:.0%} of its letters are outside "
                "Latin script (code point > U+024F)",
    "moderation": "no turn flagged by openai_moderation; WildChat: toxic false; redacted (PII-anonymised) kept",
    "empty_message": "no empty (whitespace-only) message",
    "autogpt": f"the first user message does not open with {AUTOGPT_PREFIX!r} (AutoGPT agent-loop logs)",
    "short": f">= {MIN_CHARS:,} chars in all",
    "degenerate": f"unique word-13-gram ratio >= {REP_MIN} and < {ECHO_MAX:.0%} of the longest message's 13-grams in "
                  "the other messages",
    "one_paste": f"the longest message holds <= {LONGEST_SHARE:.0%} of the chat's chars",
    "junk": f"<= {LONG_WORD_MAX:.0%} of the chars in whitespace-free runs longer than {LONG_WORD} chars",
    "decontam": "13-gram rule vs every kvt.evals.benches eval item set + LoCoMo",
    "duplicate_first_user": "one conversation per sha256(first user message stripped), the longest kept (ties: uid)",
}


# ------------------------------------------------------------------------------------------------- stage 2
def bin_needs(n: int) -> list[int]:
    """Rows per bin: ``n`` spread evenly over :data:`BINS` (the first bins take the remainder)."""
    q, r = divmod(n, len(BINS))
    return [q + (b < r) for b in range(len(BINS))]


def slot_order(needs: Sequence[int]) -> list[tuple[int, int]]:
    """The (bin, index) of every row in file order: round robin over the bins (index 0 of every bin, then 1, ...)."""
    return [(b, s) for s in range(max(needs)) for b in range(len(needs)) if s < needs[b]]


Ladder = Callable[[Sequence[Mapping[str, str]], int], dict[int, int]]
"""``ladder(msgs, cap)`` -> ``{k: history tokens of msgs[:2k]}`` for k = 1, 2, ... until one reaches ``cap``."""
LADDER_CHECK = 8
"""Fast builds: a fast ``ladder`` is checked against the exact counts on every k of the first plain conversations."""


def exact_ladder(history_tokens: Callable[[Sequence[Mapping[str, str]]], int]) -> Ladder:
    """The exact :data:`Ladder`: every history counted whole (the original rule; O(exchanges^2) tokens)."""
    def ladder(msgs: Sequence[Mapping[str, str]], cap: int) -> dict[int, int]:
        hist: dict[int, int] = {}
        for k in range(1, len(msgs) // 2 + 1):
            hist[k] = history_tokens(msgs[: 2 * k])
            if hist[k] >= cap:
                break
        return hist
    return ladder


def stage2_rows(convs: Sequence[Mapping[str, Any]], n: int, *, history_tokens: Callable[[Sequence[Mapping[str, str]]], int],
                prompt_tokens: Callable[[Sequence[Mapping[str, str]], str], int], plain: Callable[[Sequence[str]], bool],
                budget: int, family: str = "multichat", log: Callable[[str], None] = print,
                ladder: Ladder | None = None, prompt_estimate: Callable[[str, int], int] | None = None,
                jobs: int | None = 1) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """(``n`` stage-2 rows in file order, counts) of the module doc's rule. ``convs`` = candidate units (already
    disjoint from the stage-1 pool) in pin order; ``history_tokens(msgs)`` / ``prompt_tokens(msgs, ask)`` = the
    receiver's counts (``BudgetFit.history_tokens`` / ``chat_prompt_tokens``); ``plain(texts)`` = no special tokens.
    Rows ``{id, family, context: "", fill: {ask, kind, refer, turn, cut}, messages}`` (+ ``_meta`` and
    ``_prompt_tokens`` for the builder); row kind: slot rank r (file order) even = followup, odd = refer.
    Conversations are taken in ``sha256(SALT \\0 'conv' \\0 uid)`` order; each gives rows to its bins scarcest-first
    (the longest bin first), at most one per bin and :data:`MAX_ROWS_PER_CONV` in all; the cut within a bin and the
    refer-back draw come from ``Random(sha256(SALT \\0 'cut' \\0 uid \\0 bin))``.

    Fast builds (same rows): the scan stops when every bin is full; a conversation's history ladder stops at the
    longest bin still open; the plain check and the ladders of the next conversations are computed ahead in ``jobs``
    forked workers. Optional fast counts decide, then are CHECKED: ``ladder`` (e.g. ``BudgetFit.history_ladder``:
    each exchange tokenized once) and ``prompt_estimate(ask, history tokens)`` (``BudgetFit.chat_prompt_estimate``);
    afterwards the exact ``history_tokens`` of every k of the first :data:`LADDER_CHECK` plain conversations and of
    every chosen row, and the exact ``prompt_tokens`` of every cut tried, are computed in parallel -- any difference
    and the rows are rebuilt with the exact counts (counted ``fast_fallback``)."""
    from kvt.data.fastbuild import default_jobs, pmap

    exact = exact_ladder(history_tokens)
    fast = ladder or exact
    jobs = default_jobs() if jobs is None else jobs
    needs = bin_needs(n)
    order = slot_order(needs)
    kind_of = {bs: ("followup" if r % 2 == 0 else "refer") for r, bs in enumerate(order)}
    filled: dict[tuple[int, int], dict[str, Any]] = {}
    fill_n = [0] * len(BINS)
    cnt: Counter[str] = Counter()
    queue = sorted(convs, key=lambda c: _h("conv", c["uid"]))
    ahead: list[tuple[bool, dict[int, int] | None]] = []
    check: list[tuple[Sequence[Mapping[str, str]], dict[int, int]]] = []   # (msgs, fast ladder): checked exactly
    tried: list[tuple[Sequence[Mapping[str, str]], str, int]] = []        # every cut tried: (history, ask, tokens)
    for i, c in enumerate(queue):
        if all(fill_n[b] >= needs[b] for b in range(len(BINS))):
            break
        if i >= len(ahead):                  # the plain check + ladders of the next batch, in parallel
            cap = min(budget, max(BINS[b][1] for b in range(len(BINS)) if fill_n[b] < needs[b]))
            batch = queue[i: i + max(16, 8 * jobs, len(ahead) // 2)]       # batches grow: few forks

            def pre(c: Mapping[str, Any], cap: int = cap) -> tuple[bool, dict[int, int] | None]:
                ok = plain([m["content"] for m in c["messages"]])
                return ok, (fast(c["messages"], cap) if ok else None)

            ahead += pmap(pre, batch, jobs, min_per_job=2)
        cnt["convs_scanned"] += 1
        msgs = c["messages"]
        ok, hist = ahead[i]
        if not ok:
            cnt["convs_special_tokens"] += 1
            continue
        assert hist is not None
        if len(check) < LADDER_CHECK:
            check.append((msgs, hist))
        n_ex = len(msgs) // 2
        got = 0
        for b in sorted(range(len(BINS)), key=lambda b: -b):
            if got >= MAX_ROWS_PER_CONV or fill_n[b] >= needs[b]:
                continue
            lo, hi = BINS[b]
            ks = [k for k, t in hist.items() if lo <= t < min(hi, budget)]
            if not ks:
                continue
            slot = (b, fill_n[b])
            kind = kind_of[slot]
            rng = random.Random(int(_h("cut", c["uid"], str(b)), 16))
            rng.shuffle(ks)
            for k in ks:
                if kind == "followup":
                    if k >= n_ex:
                        continue
                    ask, refer, turn = msgs[2 * k]["content"].strip(), "", ""
                else:
                    j = rng.randint(1, k)
                    refer, text = REFER_TEMPLATES[rng.randrange(len(REFER_TEMPLATES))]
                    ask, turn = text.format(nth=ordinal(j)), str(j)
                pt = prompt_tokens(msgs[: 2 * k], ask) if prompt_estimate is None else prompt_estimate(ask, hist[k])
                tried.append((msgs[: 2 * k], ask, pt))
                if pt > budget:
                    cnt[f"cut_over_budget_{kind}"] += 1
                    continue
                filled[slot] = {"id": f"{family}:{c['uid']}#{k}", "family": family, "context": "",
                                "fill": {"ask": ask, "kind": kind, "refer": refer, "turn": turn, "cut": str(k)},
                                "messages": [{"role": m["role"], "content": m["content"]} for m in msgs[: 2 * k]],
                                "_meta": {"uid": c["uid"], "source": c["source"], "model": c["model"], "bin": b,
                                          "history_tokens": hist[k], "exchanges": n_ex}, "_prompt_tokens": pt}
                fill_n[b] += 1
                got += 1
                break
        cnt["convs_used"] += got > 0
    chosen = list(filled.values())
    why = ""
    if ladder is not None and (pmap(lambda x: exact(x[0], max(x[1].values())), check, jobs, min_per_job=1)
                               != [h for _m, h in check]):
        why = "a checked conversation's ladder"
    if not why and ladder is not None and (pmap(lambda r: history_tokens(r["messages"]), chosen, jobs)
                                           != [r["_meta"]["history_tokens"] for r in chosen]):
        why = "a chosen row's history tokens"
    if not why and prompt_estimate is not None and (pmap(lambda t: prompt_tokens(t[0], t[1]), tried, jobs)
                                                    != [t[2] for t in tried]):
        why = "a tried cut's prompt tokens"
    if why:
        log(f"[multichat] the fast counts differ from the exact ones ({why}): rebuilding with the exact counts")
        rows, cn = stage2_rows(convs, n, history_tokens=history_tokens, prompt_tokens=prompt_tokens, plain=plain,
                               budget=budget, family=family, log=log, jobs=jobs)
        return rows, {**cn, "fast_fallback": why}
    short = {b: needs[b] - fill_n[b] for b in range(len(BINS)) if fill_n[b] < needs[b]}
    if short:
        raise RuntimeError(f"multichat stage 2: bins short of rows {short} (needs {needs}, {dict(cnt)})")
    rows = [filled[bs] for bs in order]
    log(f"[multichat] {len(rows)} rows from {cnt['convs_used']} conversations ({dict(cnt)}; "
        f"{len(ahead) - cnt['convs_scanned']} computed ahead, unused)")
    return rows, {"needs_per_bin": needs, **dict(cnt)}


def _dest(source: str) -> str:
    return re.sub(r"\W", "_", source)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kvt.data.multichat", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pin-units", help="build data/wildchat-multichat-units-v2 from local snapshots of the pinned sources")
    for s in SOURCES:
        p.add_argument(f"--{s}", dest=_dest(s), type=Path, required=True, help=f"snapshot dir of {SOURCES[s]['repo']}@"
                                                                f"{SOURCES[s]['revision'][:8]}")
    p.add_argument("--jobs", type=int, default=None, help="file workers (default min(cores, 32))")
    p.add_argument("--max-units", type=int, default=None,
                   help="a quota pin (NEW pin name): seeded file order, early exit at the quota (pin_units)")
    p.add_argument("--pin", default=PIN, help=f"output pin (default {PIN}; give a new name with --max-units)")
    a = ap.parse_args(argv)
    if a.max_units is not None and a.pin == PIN:
        ap.error(f"--max-units builds a different pin: name it (--pin), {PIN} holds every unit")
    out = pin_units({s: getattr(a, _dest(s)) for s in SOURCES}, jobs=a.jobs, max_units=a.max_units, pin=a.pin)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
