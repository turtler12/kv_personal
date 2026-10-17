"""Constraint-table puzzles ("ctab") for the arm sup1k+ctab (report 1015_why_long_output.md §10.16; critic round 2,
scratchpads/1017_critic_round2.md §2): a NEW generator of scheduling / assignment puzzles with time-ordering clues,
written for this arm. It never uses kvt.zebra_synth, ZebraLogic, LogiQA2 or GSM-Infinite data.

* Framing: a workshop week. n participants (named people) each run one session; every participant has a different
  day (Monday.. in order), room, topic and (4-category puzzles) role.
* Sizes, fixed in advance (not matched to ZebraLogic): n in {3, 4, 5} people x k in {3, 4} categories (day, room,
  topic [, role]); 46 puzzles per (n, k) cell -> 276.
* Clues: direct facts ("Ines works in the Atrium"), negations, cross-attribute links ("the facilitator presents the
  budget review"), and TIME ORDER: earlier in the week than, the day after, not on consecutive days, exactly one day
  apart, first / last session. No houses / streets / neighbours / spatial left-right positions.
* Every puzzle has exactly ONE solution (exhaustive solver over the permutations of every category, pruned by the clues
  as categories are assigned); clues are added in random order until the solution is unique, then redundant clues are
  removed greedily (each removal re-checked), then shuffled. Seeded per puzzle: deterministic.
* Vocabulary: every pool value (names, rooms, topics, roles) whose text or any word of it is one of ZebraLogic's
  attribute values (backticked values of all 474 test puzzles) is dropped before generation (``vocab_filter``).
* Prompt: HEAD + the puzzle + a free-text request ("Work out ...") + the v1 puzzle instruction "Solve the problem step
  by step." (no JSON / grid answer, no ZebraLogic question template). The strict ZebraLogic word-13-gram rule and the
  GRID regex of kvt.generic_data are applied on top (``build_corpus``).

    python -m kvt.ctab_gen build      # -> $KVT_SELFSTUDY_DIR/generic-selfstudy-ctab-v1.jsonl (+ .meta.json)
"""

from __future__ import annotations

import hashlib
import itertools
import json
import os
import random
import re
from collections import Counter
from typing import Any

VERSION = "v1"
CTAB_NAME = "generic-selfstudy-ctab"
SIZES = ((3, 3), (3, 4), (4, 3), (4, 4), (5, 3), (5, 4))
PER_SIZE = 46
N_HELDOUT = 20  # = every v1 family's held-out share
INSTRUCTION = "Solve the problem step by step."  # = kvt.generic_data TEMPLATES["puzzle"]
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")
POOLS = {
    "name": ("Anouk", "Bastian", "Corin", "Dalia", "Emeka", "Farah", "Gideon", "Hana", "Idris", "Jolene", "Kofi",
             "Lior", "Mireille", "Nadim", "Oona", "Priya", "Quentin", "Rafferty", "Saoirse", "Tobias", "Uma",
             "Vikram", "Wendell", "Xiomara", "Yusuf", "Zelda", "Ines", "Matteo", "Leilani", "Soren", "Amara",
             "Bruno", "Celeste", "Dmitri", "Esme", "Felix", "Greta", "Hugo", "Ingrid", "Jasper"),
    "room": ("Atrium", "Library", "Studio", "Boardroom", "Annex", "Loft", "Gallery", "Cedar Room", "Harbor Room",
             "Summit Room", "Workshop Hall", "Seminar Room"),
    "topic": ("budget review", "hiring plan", "security audit", "onboarding guide", "product roadmap",
              "vendor contracts", "customer feedback", "data migration", "quarterly targets", "office move",
              "release checklist", "training schedule"),
    "role": ("facilitator", "note-taker", "timekeeper", "presenter", "reviewer", "sponsor", "moderator", "scribe"),
}
CATS = {3: ("day", "room", "topic"), 4: ("day", "room", "topic", "role")}
BANNED = re.compile(r"\b(?:house|houses|street|neighbou?rs?|left|right|next to|grid|zebra)\b", re.I)


# ---------------------------------------------------------------------------------------------------- vocabulary
def zebra_vocab() -> set[str]:
    """Lower-cased attribute values of every ZebraLogic test puzzle (all 474 items: the backticked value lists)."""
    from . import reason as R
    from . import reason_benches  # noqa: F401

    out: set[str] = set()
    for it in R.REASON_BENCHES["zebralogic"].load():
        out.update(v.strip().lower() for v in re.findall(r"`([^`]+)`", it.context))
    return out


def vocab_filter(vocab: set[str]) -> tuple[dict[str, tuple[str, ...]], dict[str, list[str]]]:
    """(filtered pools, dropped values per pool): a value is dropped if it, or any of its words, is a ZebraLogic
    attribute value."""
    pools, dropped = {}, {}
    for k, vals in POOLS.items():
        keep, drop = [], []
        for v in vals:
            words = set(re.findall(r"[a-z0-9]+", v.lower()))
            (drop if v.lower() in vocab or words & vocab else keep).append(v)
        pools[k], dropped[k] = tuple(keep), drop
    return pools, dropped


# ---------------------------------------------------------------------------------------------------- solver
# A solution / assignment: {cat: tuple p -> value index} for the non-name categories; people are 0..n-1 (name = id).
# A clue: (kind, d1, d2) with descriptors d = (cat, value index) ("name" descriptors: value = person).
KINDS_ORDER = ("before", "after1", "notconsec", "gap2")


def _who(a: dict, inv: dict, d: tuple[str, int]) -> int:
    return d[1] if d[0] == "name" else inv[d[0]][d[1]]


def clue_cats(c: tuple) -> set[str]:
    kind, d1, d2 = c
    s = {d1[0], d2[0]} - {"name"}
    return s | {"day"} if kind in KINDS_ORDER else s


def holds(c: tuple, a: dict, inv: dict) -> bool:
    kind, d1, d2 = c
    p1, p2 = _who(a, inv, d1), _who(a, inv, d2)
    if kind == "same":
        return p1 == p2
    if kind == "diff":
        return p1 != p2
    if p1 == p2:  # every ordering clue talks about two different people
        return False
    t1, t2 = a["day"][p1], a["day"][p2]
    return {"before": t1 < t2, "after1": t2 == t1 + 1, "notconsec": abs(t1 - t2) != 1,
            "gap2": abs(t1 - t2) == 2}[kind]


def count_solutions(n: int, cats: tuple[str, ...], clues: list[tuple], limit: int = 2) -> int:
    """Number of assignments satisfying every clue (stops at ``limit``): categories assigned one at a time as
    permutations; a clue is checked as soon as all its categories are assigned."""
    perms = list(itertools.permutations(range(n)))
    by_level: list[list[tuple]] = [[] for _ in cats]
    for c in clues:
        need = clue_cats(c)
        by_level[max(cats.index(x) for x in need)].append(c)
    found = 0
    a: dict = {}
    inv: dict = {}

    def rec(level: int) -> bool:
        nonlocal found
        if level == len(cats):
            found += 1
            return found >= limit
        cat = cats[level]
        for p in perms:
            a[cat] = p
            inv[cat] = tuple(sorted(range(n), key=lambda q: p[q]))  # value -> person
            if all(holds(c, a, inv) for c in by_level[level]) and rec(level + 1):
                return True
        del a[cat], inv[cat]
        return False

    rec(0)
    return found


# ---------------------------------------------------------------------------------------------------- generator
def _random_clue(rng: random.Random, n: int, cats: tuple[str, ...], sol: dict, inv: dict) -> tuple:
    """One clue that is TRUE of ``sol``."""
    desc_cats = ("name",) + tuple(c for c in cats if c != "day")

    def desc(p: int, cat: str) -> tuple[str, int]:
        return (cat, p) if cat == "name" else (cat, sol[cat][p])

    while True:
        kind = rng.choices(("same", "diff", "before", "after1", "notconsec", "gap2"), (4, 3, 3, 2, 1, 1))[0]
        if kind in ("same", "diff"):
            c1, c2 = rng.sample(("name",) + cats, 2)
            p1 = rng.randrange(n)
            p2 = p1 if kind == "same" else rng.choice([q for q in range(n) if q != p1])
            c = (kind, desc(p1, c1), desc(p2, c2))
        else:
            p1, p2 = rng.sample(range(n), 2)
            c = (kind, desc(p1, rng.choice(desc_cats)), desc(p2, rng.choice(desc_cats)))
        if holds(c, sol, inv):
            return c


def make_puzzle(n: int, k: int, idx: int, pools: dict[str, tuple[str, ...]]) -> dict:
    """One uniquely solvable puzzle, deterministic in (n, k, idx)."""
    rng = random.Random(int(hashlib.sha256(f"ctab-{VERSION}:{n}x{k}:{idx}".encode()).hexdigest()[:16], 16))
    cats = CATS[k]
    names = rng.sample(pools["name"], n)
    values = {"day": list(DAYS[:n])}
    for c in cats[1:]:
        values[c] = rng.sample(pools[c], n)
    sol = {c: tuple(rng.sample(range(n), n)) for c in cats}
    inv = {c: tuple(sorted(range(n), key=lambda q: sol[c][q])) for c in cats}
    clues: list[tuple] = []
    seen: set = set()
    while count_solutions(n, cats, clues) != 1:
        c = _random_clue(rng, n, cats, sol, inv)
        if c not in seen:
            seen.add(c)
            clues.append(c)
    for c in list(clues):  # greedy redundancy removal (keeps uniqueness)
        rest = [x for x in clues if x != c]
        if count_solutions(n, cats, rest) == 1:
            clues = rest
    rng.shuffle(clues)
    assert count_solutions(n, cats, clues) == 1
    gold = {names[p]: {c: values[c][sol[c][p]] for c in cats} for p in range(n)}
    return {"n": n, "k": k, "idx": idx, "names": names, "values": values, "clues": clues, "gold": gold,
            "text": render(names, values, cats, clues)}


# ---------------------------------------------------------------------------------------------------- rendering
def _np(d: tuple[str, int], names: list[str], values: dict) -> str:
    cat, v = d
    if cat == "name":
        return names[v]
    val = values[cat][v]
    return {"day": f"the participant scheduled on {val}", "room": f"the participant in the {val}",
            "topic": f"the participant presenting the {val}", "role": f"the {val}"}[cat]


def _pred(d: tuple[str, int], values: dict, neg: bool) -> str:
    cat, v = d
    val = values[cat][v]
    pos = {"day": f"is scheduled on {val}", "room": f"works in the {val}", "topic": f"presents the {val}",
           "role": f"is the {val}"}
    negs = {"day": f"is not scheduled on {val}", "room": f"does not work in the {val}",
            "topic": f"does not present the {val}", "role": f"is not the {val}"}
    return (negs if neg else pos)[cat]


def _cap(s: str) -> str:
    return s[0].upper() + s[1:]


def clue_text(c: tuple, names: list[str], values: dict) -> str:
    kind, d1, d2 = c
    if kind in ("same", "diff"):
        if d2[0] == "name":  # put the person first: "Ines is the facilitator"
            d1, d2 = d2, d1
        if d2[0] == "day" and d2[1] in (0, len(values["day"]) - 1) and kind == "same":
            return f"{_cap(_np(d1, names, values))} has the {'first' if d2[1] == 0 else 'last'} session of the week."
        return f"{_cap(_np(d1, names, values))} {_pred(d2, values, kind == 'diff')}."
    a, b = _np(d1, names, values), _np(d2, names, values)
    if kind == "before":
        return f"{_cap(a)} is scheduled earlier in the week than {b}."
    if kind == "after1":
        return f"{_cap(b)} is scheduled the day after {a}."
    if kind == "notconsec":
        return f"{_cap(a)} and {b} are not scheduled on consecutive days."
    return f"Exactly one day separates the sessions of {a} and {b}."


def render(names: list[str], values: dict, cats: tuple[str, ...], clues: list[tuple]) -> str:
    n = len(names)
    plural = {"day": "Days", "room": "Rooms", "topic": "Topics", "role": "Roles"}
    others = [c for c in cats if c != "day"]
    share = ", ".join(f"a {c}" for c in ["day", *others][:-1]) + f" or a {cats[-1]}"
    lines = [f"A team is planning a workshop week. {n} participants each run exactly one session: "
             f"{', '.join(names[:-1])} and {names[-1]}. No two participants share {share}.", ""]
    lines.append(f"- {plural['day']}: {', '.join(values['day'])} (in this order, one session per day)")
    for c in others:
        lines.append(f"- {plural[c]}: {', '.join(values[c])}")
    lines += ["", "Clues:"] + [f"{i}. {clue_text(c, names, values)}" for i, c in enumerate(clues, 1)]
    want = ", ".join(cats[:-1]) + f" and {cats[-1]}"
    lines += ["", f"Work out each participant's {want}."]
    return "\n".join(lines)


# ---------------------------------------------------------------------------------------------------- corpus
def puzzles(pools: dict[str, tuple[str, ...]]) -> list[dict]:
    """The 276 puzzles, interleaved over the size cells (cell order SIZES, round robin), so the held-out first 20 mix
    every size."""
    cells = [[make_puzzle(n, k, i, pools) for i in range(PER_SIZE)] for n, k in SIZES]
    return [cells[j][i] for i in range(PER_SIZE) for j in range(len(SIZES))]


def build_corpus(log: Any = print) -> dict[str, Any]:
    """``generic-selfstudy-ctab`` v1 = generic-selfstudy v1 (byte-identical rows) + 276 ctab rows (family "ctab",
    thinking on). Row order: v1's 100 held-out rows, the first 20 ctab rows (held-out), v1's 1,280 train rows, the
    other 256 ctab rows -> distill_docs(n_train=1536, n_heldout=120) keeps every v1 row on its side."""
    from . import domain
    from .generic_data import GRID, SELFSTUDY_NAME, _prompt, decontam_texts, selfstudy_path
    from .reasoning_corpus import selfstudy_rows
    from .registry import load_tokenizer

    vocab = zebra_vocab()
    pools, dropped = vocab_filter(vocab)
    zeb: set[int] = set()
    for _, t in decontam_texts()["zebralogic"]:
        zeb.update(domain.ngram_hashes(t))
    tok = load_tokenizer("8B")
    ps = puzzles(pools)
    rows, drops = [], Counter()
    for p in ps:
        t = p["text"]
        if BANNED.search(t):
            drops["banned_word"] += 1
            continue
        if GRID.search(t):
            drops["grid_regex"] += 1
            continue
        if domain.ngram_hashes(t) & zeb:
            drops["zebralogic_13gram"] += 1
            continue
        uid = f"ctab:{p['n']}x{p['k']}:{p['idx']}"
        prefix = _prompt(t, INSTRUCTION)
        rows.append({"id": f"ctab:{uid}#0", "family": "ctab", "category": "puzzle", "source": "ctab",
                     "parts": [uid], "template": "solve", "thinking": True, "prefix": prefix, "response": "",
                     "prefix_tokens": len(tok.encode(prefix, add_special_tokens=False)),
                     "context_tokens": len(tok.encode(t, add_special_tokens=False)), "response_tokens": 0,
                     "gold": p["gold"], "n_clues": len(p["clues"])})
    if len(rows) != len(ps):
        raise SystemExit(f"ctab: {sum(drops.values())} puzzles dropped by the filters ({dict(drops)}); the corpus "
                         "needs exactly 276 rows -- change the pools / generator, not the dose")
    v1 = selfstudy_rows(SELFSTUDY_NAME, 1_380, None)  # pinned sha256
    out = v1[:100] + rows[:N_HELDOUT] + v1[100:] + rows[N_HELDOUT:]
    path = selfstudy_path(CTAB_NAME)
    payload = "".join(json.dumps(x, ensure_ascii=False) + "\n" for x in out).encode("utf-8")
    tmp = path.with_suffix(".tmp")
    tmp.write_bytes(payload)
    os.replace(tmp, path)
    nc = [r["n_clues"] for r in rows]
    meta = {"name": CTAB_NAME, "version": VERSION, "n": len(out), "n_heldout": 100 + N_HELDOUT,
            "n_train": len(out) - 100 - N_HELDOUT, "sha256": hashlib.sha256(payload).hexdigest(),
            "from": f"{SELFSTUDY_NAME} {VERSION} + {len(rows)} ctab rows", "sizes": SIZES, "per_size": PER_SIZE,
            "pool_sizes": {k: len(v) for k, v in pools.items()}, "vocab_dropped": dropped,
            "zebra_vocab_values": len(vocab), "filter_drops": dict(drops),
            "clues_min_mean_max": [min(nc), round(sum(nc) / len(nc), 1), max(nc)],
            "clues_mean_by_size": {f"{n}x{k}": round(sum(r["n_clues"] for r in rows if r["id"].startswith(
                f"ctab:ctab:{n}x{k}:")) / PER_SIZE, 1) for n, k in SIZES},
            "prefix_tokens_max": max(r["prefix_tokens"] for r in rows),
            "prefix_tokens_mean": round(sum(r["prefix_tokens"] for r in rows) / len(rows), 1)}
    path.with_suffix(".meta.json").write_text(json.dumps(meta, indent=1))
    log(f"[ctab] -> {path}: " + json.dumps(meta))
    return meta


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["build", "show"])
    ap.add_argument("--n", type=int, default=2)
    a = ap.parse_args(argv)
    if a.cmd == "build":
        build_corpus()
    else:
        pools, dropped = vocab_filter(zebra_vocab())
        print("dropped:", dropped)
        for p in puzzles(pools)[: a.n]:
            print(p["text"], "\n", json.dumps(p["gold"]), "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
