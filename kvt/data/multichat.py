"""Real multi-turn chats, the 6th generic family ``multichat`` of stage 1 (``configs/pools/generic-mix-v3.toml``) and
stage 2 (``generic-selfstudy-v3-*``): the units pin ``multichat-units-v1`` and the stage-2 row rule.

**Sources** (pinned revisions, :data:`SOURCES`): LMSYS-Chat-1M (user decision 2026-10-24) and WildChat-4.8M (its
non-toxic release; user 2026-10-24: "find other datasets for the long end, WildChat probably", because LMSYS has one
genuine chat >= 32k tokens). The source models' assistant turns are kept as the history's assistant turns (that
diversity is wanted); no turn carries reasoning.

**Filters** (in this order; every count is in the pin's provenance; "user" = user decision, "agent" = agent default,
open for review, docs/CANONICAL_RECIPE.md decision log):

1. shape: the turns alternate user / assistant, opening with a user turn and closing with an assistant turn, and there
   are >= 2 user turns (user);
2. English: the dataset's conversation language field is ``English`` (user) and at most :data:`NONLATIN_MAX` of the
   letters are outside Latin script (agent: WildChat's field is the most frequent per-turn language, so a chat of
   pasted English code with Arabic prose is "English");
3. moderation: no turn flagged by ``openai_moderation`` (user); WildChat: also ``toxic`` false (its card);
   ``redacted`` conversations (PII anonymised by the dataset authors, LMSYS's ``NAME_<k>`` placeholders likewise) are
   kept;
4. no empty message (user);
5. not an AutoGPT agent-loop log (WildChat's first user message opens with :data:`AUTOGPT_PREFIX`; agent);
6. at least :data:`MIN_CHARS` chars in all (agent: the pin holds the long chats the family draws from);
7. not degenerate (user 2026-10-24): the whole chat's unique word-13-gram ratio (unique / all 13-grams) >= 0.5, and
   less than half of its longest message's 13-grams occur in its other messages (no echo of the transcript);
8. not one big paste: the longest message holds at most :data:`LONGEST_SHARE` of the chat's chars (agent);
9. 13-gram decontamination (``kvt.data.longdoc.decontaminate``: the refined rule) against the items of EVERY bench of
   ``kvt.evals.benches`` (MRCR, RULER, QuALITY, LongBench v2, DevEval, MATH-500, ZebraLogic, ARC, ...) and LoCoMo
   (pin ``eval-locomo-v1``) (user);
10. duplicates: one conversation per first-user-message (sha256 of the stripped text), the longest kept, across AND
    within sources (lead: across them; agent: within too, which also removes regenerated / continued copies of one
    session that would otherwise sit on both sides of the stage-1 / stage-2 split).

A conversation whose text encodes to special tokens of a build's tokenizer is dropped at build time (the pool's /
builder's existing ``plain_problems`` rule). Rows: ``{key, uid, group, source, model, license, messages, chars,
user_turns, redacted}`` (``uid`` = ``lmsys:<conversation_id>`` | ``wildchat:<first turn_identifier>``), in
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

PIN = "multichat-units-v1"
SALT = "multichat-v1"
SOURCES: dict[str, dict[str, str]] = {
    "lmsys-chat-1m": {"repo": "lmsys/lmsys-chat-1m", "revision": "200748d9d3cddcc9d782887541057aca0b18c5da",
                      "files": "data/*.parquet", "license": "LMSYS-Chat-1M Dataset License Agreement (gated)"},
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
    """The first filter of 1-8 (module doc) that drops a conversation, or None (kept)."""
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
    rep, echo = degeneracy(messages)
    if rep < REP_MIN or echo >= ECHO_MAX:
        return "degenerate"
    if max(len(m["content"]) for m in messages) > LONGEST_SHARE * len(text):
        return "one_paste"
    return None


# ------------------------------------------------------------------------------------------------- the units pin
_UNIV: dict[str, np.ndarray] = {}


def eval_benches() -> tuple[dict[str, Any], dict[str, Any]]:
    """({bench: longdoc.Bench} of every bench's eval items + LoCoMo's conversations and QA, provenance)."""
    from kvt.config.load import load_globals
    from kvt.data import longdoc as LD
    from kvt.evals.benches import bench, names
    from kvt.store.atomic import read_json

    rules = load_globals()
    out, prov = {}, {}
    for b in names():
        recs = bench(b)._load_eval(rules)
        docs = []
        for r in recs:
            texts = [str(v) for v in r.fields.values() if isinstance(v, str)] + [str(o) for o in r.options] \
                + ([r.gold] if isinstance(r.gold, str) else []) + [m.content for m in r.history]
            docs.append((r.id, LD.ngram_hashes("\n".join(texts))))
        out[b] = LD.Bench.of(b, docs)
        prov[b] = len(docs)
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

    wild = src.startswith("wildchat")
    cols = (["conversation_hash", "model", "conversation", "language", "openai_moderation", "toxic", "redacted"]
            if wild else ["conversation_id", "model", "conversation", "language", "openai_moderation"])
    cnt: Counter[str] = Counter()
    out = []
    for row in pq.read_table(f, columns=cols).to_pylist():
        cnt["read"] += 1
        msgs = [{"role": str(m["role"]), "content": m["content"] or ""} for m in row["conversation"]]
        flagged = bool(row.get("toxic")) or any((x or {}).get("flagged") for x in row["openai_moderation"])
        why = filter_conv(msgs, language=str(row["language"]), flagged=flagged)
        if why is not None:
            cnt[why] += 1
            continue
        cnt["kept"] += 1
        uid = f"wildchat:{row['conversation'][0]['turn_identifier']}" if wild else f"lmsys:{row['conversation_id']}"
        g = LD.ngram_hashes("\n\n".join(m["content"] for m in msgs))
        hits = {b: h for b, u in _UNIV.items() if len(h := LD.bench_hits(g, u))}
        users = [m["content"] for m in msgs if m["role"] == "user"]
        out.append({"key": "multichat", "uid": uid, "group": uid, "source": src, "model": str(row["model"]),
                    "license": SOURCES[src]["license"], "messages": msgs, "chars": sum(len(m["content"]) for m in msgs),
                    "user_turns": len(users), "redacted": bool(row.get("redacted", False)),
                    "_first": hashlib.sha256(users[0].strip().encode("utf-8", "surrogatepass")).hexdigest(),
                    "_hits": hits})
    data = Path(f).read_bytes()
    return src, f, cnt, out, {"file": Path(f).name, "size": len(data), "sha256": hashlib.sha256(data).hexdigest()}


def pin_units(raw: Mapping[str, Path], *, jobs: int = 48, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Build ``data/multichat-units-v1/`` on hot disk from the local snapshots ``raw[source]`` of :data:`SOURCES`
    (``huggingface_hub.snapshot_download(repo, revision=...)`` dirs). Returns the manifest's stats."""
    from kvt import paths
    from kvt.data import longdoc as LD
    from kvt.store.atomic import sha256_bytes, write_bytes_atomic, write_json_atomic

    t0 = time.time()
    if set(raw) != set(SOURCES):
        raise ValueError(f"pin_units: need a snapshot dir for each of {sorted(SOURCES)}")
    benches, bprov = eval_benches()
    _UNIV.clear()
    _UNIV.update({b: B.universe() for b, B in benches.items()})
    log(f"[multichat] {len(benches)} benches ({time.time() - t0:.0f}s)")
    work = [(s, f) for s in SOURCES for f in sorted(glob.glob(str(Path(raw[s]) / SOURCES[s]["files"])))]
    if not all(any(s == w[0] for w in work) for s in SOURCES):
        raise FileNotFoundError(f"pin_units: no parquet files under {dict(raw)}")
    counts: dict[str, Counter[str]] = {s: Counter() for s in SOURCES}
    files: dict[str, list[dict[str, Any]]] = {s: [] for s in SOURCES}
    cands: list[dict[str, Any]] = []
    with mp.get_context("fork").Pool(jobs) as pool:
        for src, _f, cnt, rows, info in pool.imap_unordered(_read_file, work):
            counts[src].update(cnt)
            files[src].append(info)
            cands += rows
    log(f"[multichat] read {len(work)} files: {sum(c['kept'] for c in counts.values()):,} kept ({time.time() - t0:.0f}s)")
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
    rows = sorted(best.values(), key=lambda c: _h("order", c["uid"]))
    for c in rows:
        del c["_first"], c["_hits"]
    payload = "".join(json.dumps(c, ensure_ascii=False) + "\n" for c in rows).encode("utf-8")
    per = {s: {**dict(counts[s]), "units": sum(c["source"] == s for c in rows)} for s in SOURCES}
    prov = {"sources": {s: {**SOURCES[s], "parquet": sorted(files[s], key=lambda x: x["file"])} for s in SOURCES},
            "filters": FILTER_RULES, "order": f"sha256('{SALT}\\0order\\0' + uid)",
            "fields": "key, uid (lmsys:<conversation_id> | wildchat:<first turn_identifier>), group (= uid), source, "
                      "model, license, messages [{role, content}], chars, user_turns, redacted",
            "decontam": {"rule": "kvt.data.longdoc.decontaminate (pool common 10, drop count 100, drop frac 0.03 with "
                                 ">= 50 shared)", "benches": bprov, **dsumm}, "counts": per}
    base = paths.hot(paths.data_rel(PIN))
    write_bytes_atomic(base / "units.jsonl", payload)
    stats = {"units": len(rows), "by_source": dict(Counter(c["source"] for c in rows)),
             "built_seconds": round(time.time() - t0)}
    write_json_atomic(base / "MANIFEST.json", {
        "pin": PIN, "files": [{"path": "units.jsonl", "size": len(payload), "sha256": sha256_bytes(payload)}],
        "source": "python -m kvt.data.multichat pin-units (kvt/data/multichat.py)", "provenance": prov,
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "stats": stats})
    log(f"[multichat] {PIN}: {len(rows):,} units, sha256 {sha256_bytes(payload)} ({time.time() - t0:.0f}s)")
    return {"pin": PIN, "sha256": sha256_bytes(payload), **stats, "counts": per}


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
    "decontam": "13-gram rule vs every kvt.evals.benches eval item set + LoCoMo",
    "duplicate_first_user": "one conversation per sha256(first user message stripped), the longest kept (ties: "
                            "source order lmsys, wildchat; then uid), across and within sources",
}


# ------------------------------------------------------------------------------------------------- stage 2
def bin_needs(n: int) -> list[int]:
    """Rows per bin: ``n`` spread evenly over :data:`BINS` (the first bins take the remainder)."""
    q, r = divmod(n, len(BINS))
    return [q + (b < r) for b in range(len(BINS))]


def slot_order(needs: Sequence[int]) -> list[tuple[int, int]]:
    """The (bin, index) of every row in file order: round robin over the bins (index 0 of every bin, then 1, ...)."""
    return [(b, s) for s in range(max(needs)) for b in range(len(needs)) if s < needs[b]]


def stage2_rows(convs: Sequence[Mapping[str, Any]], n: int, *, history_tokens: Callable[[Sequence[Mapping[str, str]]], int],
                prompt_tokens: Callable[[Sequence[Mapping[str, str]], str], int], plain: Callable[[Sequence[str]], bool],
                budget: int, family: str = "multichat", log: Callable[[str], None] = print
                ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """(``n`` stage-2 rows in file order, counts) of the module doc's rule. ``convs`` = candidate units (already
    disjoint from the stage-1 pool) in pin order; ``history_tokens(msgs)`` / ``prompt_tokens(msgs, ask)`` = the
    receiver's counts (``BudgetFit.history_tokens`` / ``chat_prompt_tokens``); ``plain(texts)`` = no special tokens.
    Rows ``{id, family, context: "", fill: {ask, kind, refer, turn, cut}, messages}``; row kind: slot rank r (file
    order) even = followup, odd = refer. Conversations are taken in ``sha256(SALT \\0 'conv' \\0 uid)`` order; each
    gives rows to its bins scarcest-first (the longest bin first), at most one per bin and
    :data:`MAX_ROWS_PER_CONV` in all; the cut within a bin and the refer-back draw come from
    ``Random(sha256(SALT \\0 'cut' \\0 uid \\0 bin))``."""
    needs = bin_needs(n)
    order = slot_order(needs)
    kind_of = {bs: ("followup" if r % 2 == 0 else "refer") for r, bs in enumerate(order)}
    filled: dict[tuple[int, int], dict[str, Any]] = {}
    fill_n = [0] * len(BINS)
    cnt: Counter[str] = Counter()
    for c in sorted(convs, key=lambda c: _h("conv", c["uid"])):
        if all(fill_n[b] >= needs[b] for b in range(len(BINS))):
            break
        cnt["convs_scanned"] += 1
        msgs = c["messages"]
        if not plain([m["content"] for m in msgs]):
            cnt["convs_special_tokens"] += 1
            continue
        n_ex = len(msgs) // 2
        hist: dict[int, int] = {}                       # k exchanges in the history -> its tokens
        for k in range(1, n_ex + 1):
            hist[k] = history_tokens(msgs[: 2 * k])
            if hist[k] >= budget:
                break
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
                if prompt_tokens(msgs[: 2 * k], ask) > budget:
                    cnt[f"cut_over_budget_{kind}"] += 1
                    continue
                filled[slot] = {"id": f"{family}:{c['uid']}#{k}", "family": family, "context": "",
                                "fill": {"ask": ask, "kind": kind, "refer": refer, "turn": turn, "cut": str(k)},
                                "messages": [{"role": m["role"], "content": m["content"]} for m in msgs[: 2 * k]],
                                "_meta": {"uid": c["uid"], "source": c["source"], "model": c["model"], "bin": b,
                                          "history_tokens": hist[k], "exchanges": n_ex}}
                fill_n[b] += 1
                got += 1
                break
        cnt["convs_used"] += got > 0
    short = {b: needs[b] - fill_n[b] for b in range(len(BINS)) if fill_n[b] < needs[b]}
    if short:
        raise RuntimeError(f"multichat stage 2: bins short of rows {short} (needs {needs}, {dict(cnt)})")
    rows = [filled[bs] for bs in order]
    log(f"[multichat] {len(rows)} rows from {cnt['convs_used']} conversations ({dict(cnt)})")
    return rows, {"needs_per_bin": needs, **dict(cnt)}


def _dest(source: str) -> str:
    return re.sub(r"\W", "_", source)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kvt.data.multichat", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pin-units", help="build data/multichat-units-v1 from local snapshots of the pinned sources")
    for s in SOURCES:
        p.add_argument(f"--{s}", dest=_dest(s), type=Path, required=True, help=f"snapshot dir of {SOURCES[s]['repo']}@"
                                                                f"{SOURCES[s]['revision'][:8]}")
    p.add_argument("--jobs", type=int, default=48)
    a = ap.parse_args(argv)
    out = pin_units({s: getattr(a, _dest(s)) for s in SOURCES}, jobs=a.jobs)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
