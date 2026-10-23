"""Synthetic name -> name -> literal chains for the ``chain`` self-study family (``kvt.data.selfstudy_build build
--add-family chain``): the multi-hop ceiling test of the stage-2 data. RULER's variable tracking asks for every name
that ends up holding a value; the mapped cache answers with the first name only (it never follows a reverse hop
``Y = X`` from X to Y). This family trains exactly that operation on our own generic formats.

A row = one chain of 2-6 hops (``names[0]`` holds a literal, ``names[i] = names[i - 1]``: hop i copies the previous
name) plus 2-4 distractor chains of 1-5 hops with other literals (one starting from a one-character look-alike of a
chain name; in half the rows one distractor literal is a one-character look-alike of the asked value), one assignment
per line, the lines spread through a FineWeb haystack. Questions (:data:`MODES` by the caller, 70% / 30%):

* ``reverse``: "list every name that ends up holding <value>" -- answer = all names of the chain, comma-separated (any
  order is correct; the gold lists them in hop order).
* ``forward``: "what value does <last name> end up with" -- answer = the literal (all hops followed).

Styles (:data:`STYLES`; one per row, one line format per row; :func:`row_kind`): ``shell``
(``export cfg_k3=$cfg_a9``), ``python`` (``x7 = y2``, string / int literals), ``yaml`` (OmegaConf interpolation
``key: ${other}``; YAML anchors cannot chain an alias into a new anchor), ``prose`` (``The setting cfg_k3 is copied
from cfg_a9.``, several phrasings per line). In the code styles the lines appear in definition order (a name is defined before it is referenced, every chain's order
kept, chains interleaved); prose rows are in definition order or shuffled (50%).

Everything is drawn from ``random.Random`` instances seeded by the caller (deterministic per row). No benchmark text:
invented names / values, our own phrasings (:data:`PHRASINGS`); no RULER template phrase (:data:`BANNED` = the copy
family's list + RULER variable-tracking wording) and never the word ``var`` (RULER's ``VAR`` prefix) in a name, line
or question. :func:`verify` re-derives the gold from the final context alone (every line parsed, every name
resolved).
"""

from __future__ import annotations

import random
import re
from dataclasses import dataclass, field
from typing import Any

from kvt.data import copy_gen as CG

__all__ = ["BANNED", "MODES", "PHRASINGS", "STYLES", "ChainTask", "banned_in", "make_task", "parse",
           "row_kind", "verify"]

STYLES = ("shell", "python", "yaml", "prose")
MODES = ("reverse", "reverse", "forward", "reverse", "reverse", "forward", "reverse", "reverse", "forward", "reverse")
HOPS = (2, 6)                    # references in the asked chain (names = hops + 1)
DISTRACTORS = (2, 4)             # distractor chains
DISTRACTOR_HOPS = (1, 5)
VALUE_KINDS = ("number", "hex", "uuid", "base64")
BANNED = (*CG.BANNED, "assigned the value", "find all variables", "variables that are assigned", "chain(s) of",
          "variable")
_VAR = re.compile(r"var", re.I)  # RULER's VAR prefix: never in a name, a line or a question
_PREFIX = ("cfg", "opt", "env", "param", "key", "conf", "node", "slot", "flag", "ref", "src", "dst", "tmp", "base")
_ID = r"[A-Za-z_]\w*"

# ---------------------------------------------------------------------------------------------------- phrasings
PHRASINGS: dict[str, Any] = {
    "reverse": ("Several names in the text above may end up holding the value {value}, either directly or by copying "
                "it from another name. List every name whose final value is {value}, separated by commas, and nothing "
                "else.",
                "Which identifiers in the text above resolve to {value}, directly or through a series of references? "
                "Give all of them, separated by commas, in any order.",
                "Follow the references in the text above backwards from {value} and list each name that ends up with "
                "{value}. Answer with the names only, comma-separated."),
    "forward": ("What value does {name} end up with once every reference in the text above is followed? Answer with "
                "the value only.",
                "{name} is defined in terms of other names in the text above. Resolve it to its final literal value "
                "and reply with that value alone."),
    # per style: (link, literal) line formats; prose: several per line kind, drawn per line
    "shell": {"link": ("export {a}=${b}",), "final": ("export {a}={value}",)},
    "python": {"link": ("{a} = {b}",), "final": ('{a} = "{value}"',), "final_int": ("{a} = {value}",)},
    "yaml": {"link": ("{a}: ${{{b}}}",), "final": ("{a}: {value}",)},
    "prose": {"link": ("The setting {a} is copied from {b}.", "{a} takes its value from {b}.",
                       "{a} mirrors whatever {b} holds.", "Whatever {b} contains is reused for {a}."),
              "final": ("The setting {a} is set to {value}.", "{a} holds {value}.",
                        "The stored value of {a} is {value}.")},
}
# (kind, regex) per style: kind "ref" = (name, referenced name); "lit" = (name, literal); prose "ref_ba" / "lit_va" =
# the captured groups in the other order
_PATTERNS: dict[str, tuple[tuple[str, re.Pattern[str]], ...]] = {
    "shell": (("ref", re.compile(rf"^export ({_ID})=\$({_ID})$")),
              ("lit", re.compile(rf"^export ({_ID})=([^\s$\"']+)$"))),
    "python": (("ref", re.compile(rf"^({_ID}) = ({_ID})$")),
               ("lit", re.compile(rf'^({_ID}) = "([^"]+)"$')),
               ("lit", re.compile(rf"^({_ID}) = ([1-9]\d*)$"))),
    "yaml": (("ref", re.compile(rf"^({_ID}): \$\{{({_ID})\}}$")),
             ("lit", re.compile(rf"^({_ID}): ([^\s$\"'{{}}]+)$"))),
    "prose": (("ref", re.compile(rf"^The setting ({_ID}) is copied from ({_ID})\.$")),
              ("ref", re.compile(rf"^({_ID}) takes its value from ({_ID})\.$")),
              ("ref", re.compile(rf"^({_ID}) mirrors whatever ({_ID}) holds\.$")),
              ("ref_ba", re.compile(rf"^Whatever ({_ID}) contains is reused for ({_ID})\.$")),
              ("lit", re.compile(rf"^The setting ({_ID}) is set to ([^\s]+)\.$")),
              ("lit", re.compile(rf"^({_ID}) holds ([^\s]+)\.$")),
              ("lit", re.compile(rf"^The stored value of ({_ID}) is ([^\s]+)\.$"))),
}


@dataclass
class ChainTask:
    """The assignment lines (insertion order = text order when ``ordered``), the question and the gold answer (the
    generator's; the stage-2 target is the receiver's own answer)."""

    style: str
    mode: str
    blocks: list[str]
    ordered: bool
    question: str
    gold: str
    sep: str = "\n"
    detail: dict[str, Any] = field(default_factory=dict)


def _free(s: str, taken: set[str]) -> bool:
    """``s`` is not in, does not contain and is not contained in any string of ``taken`` (so every line / value occurs
    once by construction), and has no 'var'."""
    return not _VAR.search(s) and not any(s in t or t in s for t in taken)


def _ident(rng: random.Random, prefix: str | None, taken: set[str]) -> str:
    while True:
        p = prefix or rng.choice(_PREFIX)
        n = p + "_" + "".join(rng.choice(CG._ALNUM) for _ in range(rng.randint(2, 4)))
        if _free(n, taken):
            taken.add(n)
            return n


def _lookalike_name(rng: random.Random, n: str, taken: set[str]) -> str:
    for _ in range(100):
        out = CG.lookalike(rng, n, set(), "ident", lo=n.index("_") + 1)
        if _free(out, taken):
            taken.add(out)
            return out
    raise RuntimeError(f"no look-alike of {n!r}")


def _value(rng: random.Random, kind: str, taken: set[str]) -> str:
    while True:
        v = CG.high_entropy(rng, kind)
        if _free(v, taken):
            taken.add(v)
            return v


def _lookalike_value(rng: random.Random, v: str, kind: str, taken: set[str]) -> str:
    for _ in range(100):
        out = CG.lookalike(rng, v, set(), kind, lo=1)
        if _free(out, taken):
            taken.add(out)
            return out
    raise RuntimeError(f"no look-alike of {v!r}")


def _line(rng: random.Random, style: str, kind: str, a: str, b: str = "", value: str = "",
          value_kind: str = "") -> str:
    ph = PHRASINGS[style]
    if kind == "link":
        return rng.choice(ph["link"]).format(a=a, b=b)
    if style == "python" and value_kind == "number":
        return ph["final_int"][0].format(a=a, value=value)
    return rng.choice(ph["final"]).format(a=a, value=value)


def row_kind(k: int) -> tuple[str, str]:
    """(style, question mode) of row k: ``STYLES[k % 4]``, ``MODES[(k // 4) % 10]`` (every style 7 reverse : 3
    forward)."""
    return STYLES[k % len(STYLES)], MODES[(k // len(STYLES)) % len(MODES)]


def make_task(style: str, mode: str, rng: random.Random) -> ChainTask:
    """One row's chain task (module doc)."""
    if style not in STYLES or mode not in ("reverse", "forward"):
        raise ValueError(f"chain task: style {style!r}, mode {mode!r}")
    taken: set[str] = set()
    vtaken: set[str] = set()
    shared = rng.random() < 0.5
    prefix = rng.choice(_PREFIX) if shared else None
    upper = style == "shell" and rng.random() < 0.5
    kind = rng.choice(VALUE_KINDS)
    if style == "prose":                              # a prose literal ends its sentence: no base64 ('/' '+')
        kind = rng.choice(("number", "hex", "uuid"))
    hops = rng.randint(*HOPS)
    names = [_ident(rng, prefix, taken) for _ in range(hops + 1)]
    value = _value(rng, kind, vtaken)
    chains: list[tuple[list[str], str]] = [(names, value)]
    look_value = rng.random() < 0.5 and kind != "base64"
    distract = []
    for j in range(rng.randint(*DISTRACTORS)):
        dh = rng.randint(*DISTRACTOR_HOPS)
        first = _lookalike_name(rng, rng.choice(names), taken) if j == 0 else _ident(rng, prefix, taken)
        dn = [first] + [_ident(rng, prefix, taken) for _ in range(dh)]
        dv = _lookalike_value(rng, value, kind, vtaken) if (j == 1 and look_value) else _value(rng, kind, vtaken)
        chains.append((dn, dv))
        distract.append({"names": dn, "value": dv})

    def show(n: str) -> str:
        return n.upper() if upper else n

    per_chain = []
    for ns, v in chains:                              # definition order: the literal, then each copy
        ls = [_line(rng, style, "final", show(ns[0]), value=v, value_kind=kind)]
        ls += [_line(rng, style, "link", show(b), show(a)) for a, b in zip(ns, ns[1:], strict=False)]
        per_chain.append(ls)
    ordered = style != "prose" or rng.random() < 0.5
    if ordered:                                       # interleave the chains, each in its own order
        slots = [i for i, ls in enumerate(per_chain) for _ in ls]
        rng.shuffle(slots)
        nxt = [0] * len(per_chain)
        blocks = []
        for i in slots:
            blocks.append(per_chain[i][nxt[i]])
            nxt[i] += 1
    else:
        blocks = [x for ls in per_chain for x in ls]
        rng.shuffle(blocks)
    shown = [show(n) for n in names]
    if mode == "reverse":
        q = rng.choice(PHRASINGS["reverse"]).format(value=value)
        gold = ", ".join(shown)
    else:
        q = rng.choice(PHRASINGS["forward"]).format(name=shown[-1])
        gold = value
    return ChainTask(style, mode, blocks, ordered, q, gold, "\n",
                     {"hops": hops, "names": shown, "value": value, "value_kind": kind, "shared_prefix": shared,
                      "upper": upper, "lookalike_value": look_value,
                      "distractor_chains": [{"names": [show(n) for n in d["names"]], "value": d["value"]}
                                            for d in distract]})


# ---------------------------------------------------------------------------------------------------- checks
def parse(context: str, style: str) -> dict[str, list[tuple[str, str, int]]]:
    """Every assignment line of ``style`` in ``context``: name -> [(kind 'ref' | 'lit', target, line index)]."""
    defs: dict[str, list[tuple[str, str, int]]] = {}
    for i, x in enumerate(context.split("\n")):
        for kind, pat in _PATTERNS[style]:
            m = pat.match(x)
            if m:
                a, b = (m[2], m[1]) if kind == "ref_ba" else (m[1], m[2])
                defs.setdefault(a, []).append(("ref" if kind.startswith("ref") else "lit", b, i))
                break
    return defs


def _resolve(defs: dict[str, list[tuple[str, str, int]]], n: str) -> str | None:
    seen = set()
    while n not in seen:
        seen.add(n)
        d = defs.get(n, [])
        if len(d) != 1:
            return None
        kind, x, _ = d[0]
        if kind == "lit":
            return x
        n = x
    return None


def banned_in(task: ChainTask) -> list[str]:
    """Banned phrases in the generated text (lines + question), incl. 'var' anywhere (RULER's VAR prefix)."""
    text = " ".join([*task.blocks, task.question])
    out = [b for b in BANNED if b in text.lower()]
    return out + (["'var'"] if _VAR.search(text) else [])


def verify(context: str, task: ChainTask) -> list[str]:
    """Problems (empty = ok): every line once; every chain / distractor name defined exactly once; the gold re-derived
    from ``context`` alone (reverse: the set of names resolving to the value == the gold names; forward: the asked
    name resolves to the gold); the value occurs once in the context; ordered rows define before reference."""
    bad: list[str] = []
    if any(context.count(b) != 1 for b in task.blocks):
        bad.append("a line is missing or repeated")
    d = task.detail
    defs = parse(context, task.style)
    every = [*d["names"], *(n for c in d["distractor_chains"] for n in c["names"])]
    for n in every:
        if len(defs.get(n, [])) != 1:
            bad.append(f"{n}: defined {len(defs.get(n, []))} times")
    if context.count(d["value"]) != 1:
        bad.append("the value does not occur exactly once")
    holders = {n for n in defs if _resolve(defs, n) == d["value"]}
    if holders != set(d["names"]):
        bad.append(f"names resolving to the value {sorted(holders)} != the chain {sorted(d['names'])}")
    if task.mode == "reverse":
        if set(task.gold.split(", ")) != holders or d["value"] not in task.question:
            bad.append("reverse gold differs from the names resolving to the value")
    else:
        asked = d["names"][-1]
        if _resolve(defs, asked) != task.gold or asked not in task.question:
            bad.append("forward gold differs from the asked name's resolved value")
    for c in d["distractor_chains"]:
        if any(_resolve(defs, n) != c["value"] for n in c["names"]):
            bad.append("a distractor chain does not resolve to its own value")
    if task.ordered:
        for n in every:
            for kind, x, i in defs.get(n, []):
                if kind == "ref" and not any(j < i for _k, _x, j in defs.get(x, [])):
                    bad.append(f"{n} references {x} before it is defined")
    return bad
