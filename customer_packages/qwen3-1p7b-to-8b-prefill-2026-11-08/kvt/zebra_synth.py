"""Synthetic ZebraLogic-style logic-grid puzzles: unlimited, decontaminated training contexts for reasoning maps.

Why: the reasoning-trace recipe (kvt/reason_distill.py) is limited by the number of DISTINCT training puzzles
(ZebraLogic has only 517 non-eval puzzles; 115 → 230 → 460 puzzles gave .45 → .64 → .78 on the dev set). This module
generates fresh puzzles in ZebraLogic's exact text format (same 25 attribute families, value sets, entity phrases and
clue relations, same instruction / question / option format), in the EVAL size buckets (Medium + Large), each with a
UNIQUE solution verified by a backtracking solver, clues pruned to a minimal-ish set. No eval puzzle is ever produced
(a generated puzzle whose text equals an eval puzzle is dropped -- vanishingly unlikely anyway).

    from kvt import zebra_synth; items = zebra_synth.items(2000)      # cached under $HF_HOME/kvt-raw/zebra_synth/
    python -m kvt.zebra_synth 2000 --procs 32                          # build the cache
"""

from __future__ import annotations

import itertools
import json
import os
import random
from pathlib import Path
from typing import Any

VERSION = "v1"
SIZES = [(3, 4), (3, 5), (3, 6), (4, 3), (4, 4), (4, 5), (4, 6), (5, 2), (5, 3), (5, 4), (6, 2), (6, 3)]  # = eval buckets
ORD = ["first", "second", "third", "fourth", "fifth", "sixth"]
KIND_WEIGHTS = {"notin": 0.25, "in": 0.20, "same": 0.30, "left": 0.07, "somewhere_left": 0.05, "somewhere_right": 0.05,
                "next": 0.05, "one_between": 0.03}  # ~ ZebraLogic's clue-kind frequencies

# attribute: (header line, question key, values, entity phrase for value v)
ATTRS: dict[str, tuple[str, str, list[str], Any]] = {
    "name": ("Each person has a unique name", "Name", ["Alice", "Arnold", "Bob", "Carol", "Eric", "Peter"], lambda v: v),
    "mother": ("The mothers' names in different houses are unique", "Mother",
               ["Aniya", "Holly", "Janelle", "Kailyn", "Penny", "Sarah"], lambda v: f"The person whose mother's name is {v}"),
    "child": ("Each mother is accompanied by their child", "Children",
              ["Alice", "Bella", "Fred", "Meredith", "Samantha", "Timothy"], lambda v: f"The person who is the mother of {v}"),
    "color": ("Each person has a favorite color", "Color", ["blue", "green", "purple", "red", "white", "yellow"],
              lambda v: f"The person who loves {v}"),
    "birthday": ("Each person has a unique birthday month", "Birthday", ["april", "feb", "jan", "mar", "may", "sept"],
                 lambda v: f"The person whose birthday is in {dict(april='April', feb='February', jan='January', mar='March', may='May', sept='September')[v]}"),
    "drink": ("Each person has a unique favorite drink", "Drink", ["boba tea", "coffee", "milk", "root beer", "tea", "water"],
              lambda v: f"The {v} drinker"),
    "hobby": ("Each person has a unique hobby", "Hobby",
              ["cooking", "gardening", "knitting", "painting", "photography", "woodworking"], lambda v: f"The person who loves {v}"),
    "education": ("Each person has a unique level of education", "Education",
                  ["associate", "bachelor", "doctorate", "high school", "master", "trade school"],
                  lambda v: {"associate": "The person with an associate's degree", "bachelor": "The person with a bachelor's degree",
                             "doctorate": "The person with a doctorate", "high school": "The person with a high school diploma",
                             "master": "The person with a master's degree", "trade school": "The person who attended trade school"}[v]),
    "pet": ("Each person has a unique type of pet", "Pet", ["bird", "cat", "dog", "fish", "hamster", "rabbit"],
            lambda v: f"The person with a pet {v}"),
    "occupation": ("Each person has an occupation", "Occupation", ["artist", "doctor", "engineer", "lawyer", "nurse", "teacher"],
                   lambda v: f"The person who is {'an' if v[0] in 'aeiou' else 'a'} {v}"),
    "house": ("Each person lives in a unique style of house", "HouseStyle",
              ["colonial", "craftsman", "mediterranean", "modern", "ranch", "victorian"], lambda v: f"The person in a {v}-style home"),
    "vacation": ("Each person prefers a unique type of vacation", "Vacation",
                 ["beach", "camping", "city", "cruise", "cultural", "mountain"],
                 lambda v: {"beach": "The person who loves beach vacations", "camping": "The person who enjoys camping trips",
                            "city": "The person who prefers city breaks", "cruise": "The person who loves going on cruises",
                            "cultural": "The person on a cultural tour", "mountain": "The person who enjoys mountain retreats"}[v]),
    "smoothie": ("Everyone has a favorite smoothie", "Smoothie",
                 ["blueberry", "cherry", "desert", "dragonfruit", "lime", "watermelon"], lambda v: f"The {v.capitalize()} smoothie lover"),
    "cigar": ("Everyone has a unique favorite cigar", "Cigar",
              ["blends", "blue master", "dunhill", "pall mall", "prince", "yellow monster"],
              lambda v: f"The person partial to {v.title()}"),
    "lunch": ("Everyone has something unique for lunch", "Food",
              ["grilled cheese", "pizza", "soup", "spaghetti", "stew", "stir fry"], lambda v: f"The person who loves eating {v}"),
    "book": ("People have unique favorite book genres", "BookGenre",
             ["biography", "fantasy", "historical fiction", "mystery", "romance", "science fiction"],
             lambda v: f"The person who loves {v} books"),
    "music": ("People have unique favorite music genres", "MusicGenre",
              ["classical", "country", "hip hop", "jazz", "pop", "rock"], lambda v: f"The person who loves {v} music"),
    "sport": ("People have unique favorite sports", "FavoriteSport",
              ["baseball", "basketball", "soccer", "swimming", "tennis", "volleyball"], lambda v: f"The person who loves {v}"),
    "hair": ("People have unique hair colors", "HairColor", ["auburn", "black", "blonde", "brown", "gray", "red"],
             lambda v: f"The person who has {v} hair"),
    "height": ("People have unique heights", "Height", ["average", "short", "super tall", "tall", "very short", "very tall"],
               lambda v: f"The person who is {v}" if v != "average" else "The person who has an average height"),
    "car": ("People own unique car models", "CarModel",
            ["bmw 3 series", "chevrolet silverado", "ford f150", "honda civic", "tesla model 3", "toyota camry"],
            lambda v: f"The person who owns a {' '.join(w.upper() if w in ('bmw',) else ('F-150' if w == 'f150' else w.capitalize()) for w in v.split())}"),
    "phone": ("People use unique phone models", "PhoneModel",
              ["google pixel 6", "huawei p50", "iphone 13", "oneplus 9", "samsung galaxy s21", "xiaomi mi 11"],
              lambda v: f"The person who uses a {' '.join('iPhone' if w == 'iphone' else ('OnePlus' if w == 'oneplus' else (w.upper() if w in ('p50', 's21') else w.capitalize())) for w in v.split())}"),
    "nationality": ("The people are of nationalities", "Nationality",
                    ["brit", "chinese", "dane", "german", "norwegian", "swede"],
                    lambda v: f"The {dict(brit='British person', chinese='Chinese', dane='Dane', german='German', norwegian='Norwegian', swede='Swedish person')[v]}"),
    "animal": ("The people keep unique animals", "Animal", ["bird", "cat", "dog", "fish", "horse", "rabbit"],
               lambda v: f"The {v} keeper" if v not in ("fish",) else "The fish enthusiast"),
    "flower": ("They all have a unique favorite flower", "Flower",
               ["carnations", "daffodils", "iris", "lilies", "roses", "tulips"],
               lambda v: f"The person who loves a bouquet of {v}" if v != "iris" else "The person who loves the vase of iris"),
}
NAME_LIKE = {"name"}  # entity phrase is the bare value (capitalised mid-sentence too)


def _ent(attr: str, v: str, lower: bool) -> str:
    s = ATTRS[attr][3](v)
    return s if attr in NAME_LIKE or not lower else s[0].lower() + s[1:]


# ---- constraints over a solution {attr: [value per house 0..n-1]} ----
# clue = (kind, (a1, v1), (a2, v2) | house index)
def _pos(sol: dict, a: str, v: str) -> int:
    return sol[a].index(v)


def _holds(c: tuple, sol: dict) -> bool:
    kind, x, y = c
    px = _pos(sol, *x)
    if kind == "in":
        return px == y
    if kind == "notin":
        return px != y
    py = _pos(sol, *y)
    return {"same": px == py, "left": px == py - 1, "somewhere_left": px < py, "somewhere_right": px > py,
            "next": abs(px - py) == 1, "one_between": abs(px - py) == 2}[kind]


def _render(c: tuple) -> str:
    kind, (a1, v1), y = c
    e1 = _ent(a1, v1, lower=False)
    if kind in ("in", "notin"):
        return f"{e1} is {'not ' if kind == 'notin' else ''}in the {ORD[y]} house."
    a2, v2 = y
    e2 = _ent(a2, v2, lower=True)
    return {"same": f"{e1} is {e2}.", "left": f"{e1} is directly left of {e2}.",
            "somewhere_left": f"{e1} is somewhere to the left of {e2}.",
            "somewhere_right": f"{e1} is somewhere to the right of {e2}.",
            "next": f"{e1} and {e2} are next to each other.",
            "one_between": f"There is one house between {_ent(a1, v1, lower=True)} and {e2}."}[kind]


_REL = {"same": lambda a, b: a == b, "left": lambda a, b: a == b - 1, "somewhere_left": lambda a, b: a < b,
        "somewhere_right": lambda a, b: a > b, "next": lambda a, b: abs(a - b) == 1, "one_between": lambda a, b: abs(a - b) == 2}


def count_solutions(n: int, attrs: list[str], vals: dict[str, list[str]], clues: list[tuple], limit: int = 2) -> int:
    """Number of solutions (stops at ``limit``). CSP: one variable per (attribute, value) = its house; all-different per
    attribute; unary clues prune domains; binary clues are forward-checked; smallest domain first."""
    var = [(a, v) for a in attrs for v in vals[a]]
    idx = {x: i for i, x in enumerate(var)}
    dom = [set(range(n)) for _ in var]
    for kind, x, y in clues:
        if kind == "in":
            dom[idx[x]] &= {y}
        elif kind == "notin":
            dom[idx[x]].discard(y)
    groups = {a: [idx[(a, v)] for v in vals[a]] for a in attrs}
    binary: list[list[tuple[int, Any, bool]]] = [[] for _ in var]  # var -> (other, relation, var_is_first)
    for kind, x, y in clues:
        if kind in _REL:
            i, j = idx[x], idx[y]
            binary[i].append((j, _REL[kind], True))
            binary[j].append((i, _REL[kind], False))
    group_of = [a for a, v in var]
    found = 0

    def rec(dom: list[set]) -> bool:
        nonlocal found
        free = [i for i in range(len(var)) if len(dom[i]) > 1]
        if any(len(d) == 0 for d in dom):
            return False
        if not free:
            found += 1
            return found >= limit
        i = min(free, key=lambda k: len(dom[k]))
        for h in sorted(dom[i]):
            nd = [set(d) for d in dom]
            nd[i] = {h}
            if propagate(nd, [i]) and rec(nd):
                return True
        return False

    def propagate(nd: list[set], queue: list[int]) -> bool:
        while queue:
            i = queue.pop()
            if len(nd[i]) != 1:
                continue
            h = next(iter(nd[i]))
            for k in groups[group_of[i]]:  # all-different
                if k != i and h in nd[k]:
                    nd[k] = nd[k] - {h}
                    if not nd[k]:
                        return False
                    if len(nd[k]) == 1:
                        queue.append(k)
            for k, rel, first in binary[i]:  # forward-check
                keep = {g for g in nd[k] if (rel(h, g) if first else rel(g, h))}
                if keep != nd[k]:
                    if not keep:
                        return False
                    nd[k] = keep
                    if len(keep) == 1:
                        queue.append(k)
        return True

    start = [set(d) for d in dom]
    if not propagate(start, [i for i in range(len(var)) if len(start[i]) == 1]):
        return 0
    rec(start)
    return found


def generate(seed: int) -> dict[str, Any]:
    rng = random.Random(f"zebra-synth-{VERSION}-{seed}")
    n, m = rng.choice(SIZES)
    attrs = ["name"] + rng.sample([a for a in ATTRS if a != "name"], m - 1)
    vals = {a: rng.sample(ATTRS[a][2], n) for a in attrs}
    sol = {a: rng.sample(vals[a], n) for a in attrs}
    pool = []
    for a in attrs:
        for v in vals[a]:
            for h in range(n):
                pool.append(("in" if _pos(sol, a, v) == h else "notin", (a, v), h))
    for a1, a2 in itertools.permutations(attrs, 2):
        for v1 in vals[a1]:
            for v2 in vals[a2]:
                for kind in ("same", "left", "somewhere_left", "somewhere_right", "next", "one_between"):
                    c = (kind, (a1, v1), (a2, v2))
                    if _holds(c, sol):
                        pool.append(c)
    # draw clue KINDS with ZebraLogic's mix (in/not-in ~45%, same-person ~30%, positional relations ~25%), then a random
    # true clue of that kind -- a uniform draw over the pool would be dominated by the many binary relations
    by_kind: dict[str, list] = {}
    for c in pool:
        by_kind.setdefault(c[0], []).append(c)
    for v in by_kind.values():
        rng.shuffle(v)
    order = []
    while any(by_kind.values()):
        kinds = [k for k in KIND_WEIGHTS if by_kind.get(k)]
        k = rng.choices(kinds, weights=[KIND_WEIGHTS[x] for x in kinds])[0]
        order.append(by_kind[k].pop())
    clues: list[tuple] = []
    for c in order:  # add true clues until the solution is unique
        clues.append(c)
        if len(clues) >= 2 and count_solutions(n, attrs, vals, clues) == 1:
            break
    for c in list(clues):  # prune redundant clues (keep uniqueness)
        rest = [x for x in clues if x is not c]
        if count_solutions(n, attrs, vals, rest) == 1:
            clues = rest
    rng.shuffle(clues)
    lines = [f"There are {n} houses, numbered 1 to {n} from left to right, as seen from across the street. Each house is "
             "occupied by a different person. Each house has a unique attribute for each of the following characteristics:"]
    for a in attrs:
        lines.append(f" - {ATTRS[a][0]}: " + ", ".join(f"`{v}`" for v in vals[a]))
    lines += ["", "## Clues:"] + [f"{i + 1}. {_render(c)}" for i, c in enumerate(clues)]
    qa = rng.choice(attrs)
    qh = rng.randrange(n)
    choices = rng.sample(vals[qa], n)
    return {"id": f"synth-{VERSION}-{seed}", "size": f"{n}x{m}", "puzzle": "\n".join(lines),
            "question": f"What is {ATTRS[qa][1]} of the person who lives in House {qh + 1}?",
            "choices": choices, "answer": sol[qa][qh], "n_clues": len(clues)}


def cache_path(n: int) -> Path:
    root = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    return root / "kvt-raw" / "zebra_synth" / f"{VERSION}-{n}.jsonl"


def build(n: int, procs: int = 16) -> Path:
    import multiprocessing as mp

    out = cache_path(n)
    if out.exists():
        return out
    from .reason_benches import _ZEBRA, _parquet

    eval_texts = {r["puzzle"].strip() for r in _parquet(*_ZEBRA)}
    with mp.get_context("fork").Pool(procs) as pool:
        rows = [r for r in pool.map(generate, range(n), chunksize=8) if r["puzzle"].strip() not in eval_texts]
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    tmp.write_text("".join(json.dumps(r) + "\n" for r in rows))
    os.replace(tmp, out)
    return out


def items(n: int) -> list[dict[str, Any]]:
    p = cache_path(n)
    if not p.exists():
        raise FileNotFoundError(f"{p} missing: python -m kvt.zebra_synth {n}")
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


if __name__ == "__main__":
    import argparse
    import time

    ap = argparse.ArgumentParser()
    ap.add_argument("n", type=int)
    ap.add_argument("--procs", type=int, default=16)
    a = ap.parse_args()
    t = time.time()
    p = build(a.n, a.procs)
    rows = items(a.n)
    from collections import Counter

    print(f"{p}: {len(rows)} puzzles in {time.time() - t:.0f}s; sizes {dict(Counter(r['size'] for r in rows))}; "
          f"mean clues {sum(r['n_clues'] for r in rows) / len(rows):.1f}")
