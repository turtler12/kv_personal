"""Synthetic exact-retrieval / multi-hop facts for the ``retrieval`` self-study family (``kvt.data.selfstudy_build
build --add-family retrieval``): records written in our own varied phrasings, inserted at paragraph / sentence
boundaries of ONE natural haystack document, and a question about them. Everything is drawn from a ``random.Random``
seeded by the caller (deterministic per row). No benchmark text: invented names / labels / values only, and no RULER
template phrase (:data:`BANNED`).

Subtypes (:data:`SUBTYPES`):

* ``kv``: key -> value lookup with HIGH-ENTROPY values (UUID / hex token / alphanumeric code / long number, one format
  per row), keys = invented item labels; look-alike distractor keys (same name with another number, a one-letter
  variant of the name, the same name under another label) carrying values of the same format; asks for one value
  (75%) or two.
* ``multihop``: a chain of 2-5 statements (``a -> b``, ``b -> c``, ..., ``z`` holds a value) scattered in random order,
  plus 2-3 distractor chains (one starting from a look-alike of a chain node); asks for the end value from the first
  name.
* ``ordinal``: 3-6 near-identical records about one subject (a town's deliveries ...) in text order, mixed with
  records about a look-alike subject and another subject; asks for one field of the n-th (or last) record of the
  subject, counted in order of appearance.
* ``aggregate``: 6-16 labelled items with a category each, scattered; asks how many have a category, which category
  is most frequent (unique by construction) or lists the ids of a category in order of appearance.
"""

from __future__ import annotations

import random
import uuid
from dataclasses import dataclass, field
from typing import Any

__all__ = ["BANNED", "PHRASINGS", "SUBTYPES", "Facts", "boundaries", "insert_records", "make_facts"]

SUBTYPES = ("kv", "multihop", "ordinal", "aggregate")
BANNED = ("magic number", "special magic", "grass is green", "sky is blue", "paul graham", "one of the special",
          "needle", "haystack", "memorize")

_SYL = ("ka", "lo", "mer", "vin", "tas", "rel", "dor", "pha", "sil", "quen", "bra", "nor", "tez", "wil", "yan",
        "gor", "bel", "fen", "ru", "sa", "tor", "vel", "zan", "mi", "os", "ar", "el", "un", "ith", "cre", "dal", "hesk")
_VOWELS = "aeiou"
_DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_ABBREV = frozenset(("al", "sp", "spp", "vs", "dr", "mr", "mrs", "ms", "st", "no", "fig", "figs", "eq", "vol", "pp",
                     "ed", "eds", "inc", "ltd", "co", "jr", "sr", "approx", "ca", "cf", "ref", "refs", "dept", "gen",
                     "gov", "prof", "rev", "sec", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct",
                     "nov", "dec", "mt", "ft", "op", "cit", "ibid", "ch", "art", "nos"))
_ORD = ("first", "second", "third", "fourth", "fifth", "sixth")

# ---------------------------------------------------------------------------------------------------- phrasings
PHRASINGS: dict[str, dict[str, tuple[str, ...]]] = {
    "kv": {
        "record": ("The {attr} for {key} is {value}.",
                   "For {key}, the {attr} on file reads {value}.",
                   "{key} was issued the {attr} {value}.",
                   "Records show that the {attr} of {key} is {value}.",
                   "Please note that {key} uses the {attr} {value}.",
                   "When {key} was registered, it received the {attr} {value}."),
        "question1": ("What is the {attr} of {key}? Reply with the {attr} only.",
                      "According to the text above, which {attr} belongs to {key}? Answer concisely.",
                      "Find {key} in the text above and give its {attr}. Answer with the value alone."),
        "question2": ("What are the {attr}s of {key} and {key2}? Give both values, in that order, and nothing else.",
                      "Give the {attr} of {key}, then the {attr} of {key2}. Answer concisely."),
    },
    "multihop": {
        "link": ("{a} is just another name for {b}.",
                 "Anything filed under {a} was moved to {b}.",
                 "{a} now points to {b}.",
                 "Requests for {a} are handled by {b}.",
                 "The team renamed {a} to {b}."),
        "final": ("{a} holds the code {value}.",
                  "The code kept under {a} is {value}.",
                  "{a} was assigned the code {value}."),
        "question": ("Start at {start} and follow each reference in the text above until you reach a code. What is "
                     "that code? Answer with the code only.",
                     "{start} leads, through one or more references in the text above, to a code. Which code? Answer "
                     "concisely.",
                     "Trace {start} through the text above to the final code it resolves to, and state that code "
                     "only."),
    },
    "ordinal": {
        "record": ("A {event} to {subject} came on {day}: {qty} {unit} of {item}, signed for by {person} under "
                   "reference {code}.",
                   "On {day}, {person} logged a {event} to {subject} with {qty} {unit} of {item} (reference {code}).",
                   "{subject} received a {event} on {day}; it carried {qty} {unit} of {item} and was checked by "
                   "{person}, reference {code}."),
        "question": ("Counting only the {event}s to {subject}, in the order they appear in the text above, what was "
                     "the {field} of the {ordinal} one? Answer concisely.",
                     "In order of appearance in the text above, which {field} is given for the {ordinal} {event} to "
                     "{subject}? Reply with the {field} only."),
    },
    "aggregate": {
        "record": ("{kind_cap} {id} was classified as {cat}.",
                   "During the review, {kind} {id} turned out to be {cat}.",
                   "The {kind} labelled {id} is {cat}.",
                   "For {kind} {id}, the {attr} was recorded as {cat}."),
        "count": ("How many {kind}s mentioned in the text above have the {attr} {cat}? Answer with a number only.",
                  "Count the {kind}s in the text above whose {attr} is {cat}. Reply with the count."),
        "most": ("Which {attr} occurs most often among the {kind}s mentioned in the text above? Answer with that "
                 "{attr} only.",),
        "list": ("List the ids of all {kind}s whose {attr} is {cat}, in the order they appear in the text above. "
                 "Answer with the ids only, separated by commas.",),
    },
}
_KV_DOMAINS = (("locker", "access code"), ("account", "reference number"), ("vault", "combination"),
               ("sample", "barcode"), ("terminal", "serial number"), ("permit", "permit number"),
               ("parcel", "tracking ID"), ("ledger", "entry key"), ("badge", "badge code"), ("cabinet", "lock code"))
_HOP_KINDS = ("folder", "project", "account", "box", "channel", "station", "file", "desk")
_EVENTS = (("delivery", "crates"), ("shipment", "pallets"), ("supply run", "boxes"), ("transfer", "barrels"),
           ("drop-off", "sacks"))
_ITEMS = ("copper wire", "grain", "glass panels", "medical kits", "timber", "paper rolls", "olive oil",
          "machine parts", "wool", "salt", "lamp oil", "rope")
_FIELDS = {"day": "day", "qty": "quantity", "item": "cargo", "person": "signatory", "code": "reference"}
_AGG = (("specimen", "classification", ("amber", "cobalt", "slate", "ivory", "umber")),
        ("ticket", "status", ("open", "closed", "deferred", "escalated")),
        ("sensor", "reading level", ("low", "nominal", "high", "critical")),
        ("canister", "seal colour", ("red", "green", "grey", "violet", "orange")))


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def name(rng: random.Random, taken: set[str]) -> str:
    """An invented capitalised name (2-3 syllables), not in ``taken`` (added)."""
    while True:
        n = _cap("".join(rng.choice(_SYL) for _ in range(rng.choice((2, 2, 3)))))
        if n not in taken and len(n) >= 4:
            taken.add(n)
            return n


def lookalike(rng: random.Random, n: str, taken: set[str]) -> str:
    """A near-duplicate of name ``n`` (one vowel swapped, a letter doubled or the last letter changed), not taken."""
    for _ in range(100):
        s = list(n)
        k = rng.randrange(3)
        idx = [i for i, c in enumerate(s) if c.lower() in _VOWELS]
        if k == 0 and idx:
            i = rng.choice(idx)
            s[i] = rng.choice([v for v in _VOWELS if v != s[i].lower()])
        elif k == 1:
            i = rng.randrange(1, len(s))
            s.insert(i, s[i])
        else:
            s[-1] = rng.choice([c for c in "aeiourlnst" if c != s[-1]])
        out = _cap("".join(s))
        if out not in taken and out != n:
            taken.add(out)
            return out
    return name(rng, taken)


def value(rng: random.Random, fmt: str) -> str:
    """A high-entropy value: ``uuid`` | ``hex`` | ``code`` (e.g. QX7-48KD-2PZ) | ``number`` (10-16 digits)."""
    if fmt == "uuid":
        return str(uuid.UUID(bytes=rng.randbytes(16), version=4))
    if fmt == "hex":
        return rng.randbytes(rng.choice((8, 10, 12))).hex()
    if fmt == "code":
        al = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
        return "-".join("".join(rng.choice(al) for _ in range(rng.choice((3, 4)))) for _ in range(3))
    if fmt == "number":
        return str(rng.randrange(1, 10)) + "".join(str(rng.randrange(10)) for _ in range(rng.randrange(9, 16)))
    raise ValueError(fmt)


def _short_id(rng: random.Random, taken: set[str]) -> str:
    while True:
        s = "".join(rng.choice("ABCDEFGHJKLMNPRSTUVWXYZ") for _ in range(2)) + "-" + str(rng.randrange(100, 1000))
        if s not in taken:
            taken.add(s)
            return s


@dataclass
class Facts:
    """The inserted records (in insertion order), whether their order matters, the question and the intended answer."""

    subtype: str
    records: list[str]
    ordered: bool
    question: str
    answer: str
    detail: dict[str, Any] = field(default_factory=dict)


def _kv(rng: random.Random, taken: set[str] | None = None) -> Facts:
    taken = set() if taken is None else taken
    label, attr = rng.choice(_KV_DOMAINS)
    fmt = rng.choice(("uuid", "hex", "code", "number"))
    two = rng.random() < 0.25
    numbered = rng.random() < 0.5
    keys: list[str] = []
    seen_keys: set[str] = set()

    def key(n: str, d: int | None, lab: str = label) -> str | None:
        k = f"{lab} {n}" + (f"-{d}" if d is not None else "")
        if k in seen_keys:
            return None
        seen_keys.add(k)
        keys.append(k)
        return k

    targets = []
    for _ in range(2 if two else 1):
        n = name(rng, taken)
        d = rng.randrange(2, 99) if numbered else None
        targets.append(key(n, d))
        for _ in range(rng.randrange(2, 4)):     # look-alikes of this key
            kind = rng.randrange(3)
            if kind == 0 and numbered:
                key(n, rng.randrange(2, 99))
            elif kind == 1 or not numbered:
                key(lookalike(rng, n, taken), d)
            else:
                key(n, d, rng.choice([lab for lab, _ in _KV_DOMAINS if lab != label]))
    for _ in range(rng.randrange(2, 6)):          # unrelated keys
        key(name(rng, taken), rng.randrange(2, 99) if numbered else None)
    keys = [k for k in keys if k]
    vals = {}
    used: set[str] = set()
    for k in keys:
        v = value(rng, fmt)
        while v in used:
            v = value(rng, fmt)
        used.add(v)
        vals[k] = v
    order = keys[:]
    rng.shuffle(order)
    recs = [_cap(rng.choice(PHRASINGS["kv"]["record"]).format(attr=attr, key=k, value=vals[k])) for k in order]
    t = [k for k in targets if k]
    if two:
        q = rng.choice(PHRASINGS["kv"]["question2"]).format(attr=attr, key=t[0], key2=t[1])
        ans = f"{vals[t[0]]}, {vals[t[1]]}"
    else:
        q = rng.choice(PHRASINGS["kv"]["question1"]).format(attr=attr, key=t[0])
        ans = vals[t[0]]
    return Facts("kv", recs, False, q, ans, {"format": fmt, "keys": len(keys), "queried": t, "values": vals})


def _multihop(rng: random.Random, taken: set[str] | None = None) -> Facts:
    taken = set() if taken is None else taken
    kind = rng.choice(_HOP_KINDS)
    fmt = rng.choice(("uuid", "hex", "code", "number"))
    hops = rng.randrange(2, 6)

    def chain(n_hops: int, first: str | None = None) -> tuple[list[str], list[str], str]:
        nodes = [first or name(rng, taken)] + [name(rng, taken) for _ in range(n_hops - 1)]
        v = value(rng, fmt)
        sents = [_cap(rng.choice(PHRASINGS["multihop"]["link"]).format(a=f"{kind} {a}", b=f"{kind} {b}"))
                 for a, b in zip(nodes, nodes[1:])]
        sents.append(_cap(rng.choice(PHRASINGS["multihop"]["final"]).format(a=f"{kind} {nodes[-1]}", value=v)))
        return nodes, sents, v

    nodes, sents, v = chain(hops)
    recs = list(sents)
    distract = []
    for j in range(rng.randrange(2, 4)):
        first = lookalike(rng, rng.choice(nodes), taken) if j == 0 else None
        dn, ds, dv = chain(rng.randrange(2, 6), first)
        recs += ds
        distract.append({"nodes": dn, "value": dv})
    rng.shuffle(recs)
    q = rng.choice(PHRASINGS["multihop"]["question"]).format(start=f"{kind} {nodes[0]}")
    return Facts("multihop", recs, False, q, v, {"hops": hops, "chain": nodes, "format": fmt,
                                                  "distractor_chains": distract})


def _ordinal(rng: random.Random, taken: set[str] | None = None) -> Facts:
    taken = set() if taken is None else taken
    event, unit = rng.choice(_EVENTS)
    subj = name(rng, taken)
    others = [lookalike(rng, subj, taken), name(rng, taken)]
    n = rng.randrange(3, 7)
    n_other = rng.randrange(2, 5)
    seq = [subj] * n + [rng.choice(others) for _ in range(n_other)]
    rng.shuffle(seq)
    recs, mine = [], []
    for s in seq:
        f = {"day": rng.choice(_DAYS), "qty": str(rng.randrange(3, 90)), "item": rng.choice(_ITEMS),
             "person": f"{name(rng, taken)} {name(rng, taken)}", "code": value(rng, "code")}
        recs.append(_cap(rng.choice(PHRASINGS["ordinal"]["record"]).format(event=event, subject=s, unit=unit, **f)))
        if s == subj:
            mine.append(f)
    which = rng.randrange(n)
    last = which == n - 1 and rng.random() < 0.3
    fld = rng.choice(tuple(_FIELDS))
    fname = _FIELDS[fld] if fld != "qty" else f"number of {unit}"
    q = rng.choice(PHRASINGS["ordinal"]["question"]).format(event=event, subject=subj, field=fname,
                                                            ordinal="last" if last else _ORD[which])
    return Facts("ordinal", recs, True, q, mine[which][fld], {"subject": subj, "lookalikes": others, "n_subject": n,
                                                              "asked": which + 1, "field": fld, "records": mine})


def _aggregate(rng: random.Random, taken: set[str] | None = None) -> Facts:
    taken = set() if taken is None else taken
    kind, attr, cats = rng.choice(_AGG)
    cats = list(cats)
    rng.shuffle(cats)
    cats = cats[: rng.choice((3, 4))]
    n = rng.randrange(6, 17)
    while True:
        labels = [rng.choice(cats) for _ in range(n)]
        cnt = {c: labels.count(c) for c in cats}
        top = sorted(cnt.values(), reverse=True)
        if top[0] > top[1]:
            break
    ids = [_short_id(rng, taken) for _ in range(n)]
    recs = [_cap(rng.choice(PHRASINGS["aggregate"]["record"]).format(kind=kind, kind_cap=_cap(kind), id=i, cat=c,
                                                                       attr=attr)) for i, c in zip(ids, labels)]
    mode = rng.choice(("count", "most", "list"))
    present = [c for c in cats if cnt[c]]
    cat = rng.choice(present)
    q = rng.choice(PHRASINGS["aggregate"][mode]).format(kind=kind, attr=attr, cat=cat)
    if mode == "count":
        ans = str(cnt[cat])
    elif mode == "most":
        ans = max(cnt, key=lambda c: cnt[c])
    else:
        ans = ", ".join(i for i, c in zip(ids, labels) if c == cat)
    return Facts("aggregate", recs, True, q, ans, {"mode": mode, "category": cat, "counts": cnt, "items": n})


def make_facts(subtype: str, rng: random.Random, taken: set[str] | None = None) -> Facts:
    """The facts of one row of ``subtype``; ``taken`` = names already used in the same document (shared, extended)."""
    return {"kv": _kv, "multihop": _multihop, "ordinal": _ordinal, "aggregate": _aggregate}[subtype](rng, taken)


# ---------------------------------------------------------------------------------------------------- insertion
def boundaries(text: str) -> list[int]:
    """Insertion points: the text start, every paragraph start (after a newline), every sentence start (after '. '
    followed by an upper-case letter, the word before the period not a single letter, dotted or an abbreviation of
    :data:`_ABBREV`: never inside 'et al. 2009', 'n. sp.', 'U.S. Army', 'Dr. Smith') and the text end."""
    out = {0}
    for i, c in enumerate(text):
        if c == "\n" and i + 1 < len(text):
            out.add(i + 1)
        elif c == "." and text[i + 1: i + 2] == " " and text[i + 2: i + 3].isupper():
            j = i
            while j > 0 and not text[j - 1].isspace():
                j -= 1
            word = text[j:i].lstrip("([\"'")
            if len(word) >= 2 and "." not in word and word.lower() not in _ABBREV:
                out.add(i + 2)
    out.add(len(text))
    return sorted(out)


def insert_records(text: str, records: list[str], fracs: list[float]) -> tuple[str, list[int]]:
    """``text`` with record i placed at the boundary nearest ``fracs[i]`` of the way through it (records sharing a
    boundary keep their order); a record at a paragraph start / the text end is its own line, else its own sentence.
    Returns (text, char offset of each record in the result)."""
    bs = boundaries(text)
    at: dict[int, list[int]] = {}
    for i, f in enumerate(fracs):
        at.setdefault(bs[min(len(bs) - 1, round(f * (len(bs) - 1)))], []).append(i)
    pieces, offs, prev = [], [0] * len(records), 0
    out_len = 0
    for b in sorted(at):
        seg = text[prev:b]
        pieces.append(seg)
        out_len += len(seg)
        line = b == 0 or b == len(text) or text[b - 1] == "\n"
        for i in at[b]:
            ins = ("\n" if b == len(text) and b and text[b - 1] != "\n" else "") + records[i] + ("\n" if line else " ")
            offs[i] = out_len + (1 if ins.startswith("\n") else 0)
            pieces.append(ins)
            out_len += len(ins)
        prev = b
    pieces.append(text[prev:])
    return "".join(pieces), offs


def fractions(rng: random.Random, n: int, ordered: bool) -> list[float]:
    """Positions (fractions of the haystack) of ``n`` records: uniform; sorted when their order must be kept."""
    f = [rng.random() for _ in range(n)]
    return sorted(f) if ordered else f


# ---------------------------------------------------------------------------------------------------- stage-1 docs
def dense_records(rng: random.Random, n_records: int) -> tuple[list[str], list[float], list[dict[str, Any]]]:
    """Records of fact groups of every subtype in turn (kv, multihop, ordinal, aggregate, kv, ...) until at least
    ``n_records``, with their positions (fractions; sorted within an ordered group, so its text order = its record
    order) -- the facts of a stage-1 retrieval document (no question). Returns (records, fractions, groups); each group
    keeps the question / answer it would have had (analysis only)."""
    recs: list[str] = []
    fracs: list[float] = []
    groups: list[dict[str, Any]] = []
    k = 0
    taken: set[str] = set()
    while len(recs) < n_records:
        f = make_facts(SUBTYPES[k % len(SUBTYPES)], rng, taken)
        if any(r in recs for r in f.records):
            continue
        groups.append({"subtype": f.subtype, "first": len(recs), "n": len(f.records), "question": f.question,
                       "answer": f.answer})
        recs += f.records
        fracs += fractions(rng, len(f.records), f.ordered)
        k += 1
    return recs, fracs, groups
