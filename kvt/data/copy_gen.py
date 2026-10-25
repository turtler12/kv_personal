"""Synthetic copy-dense tasks for the ``copy`` self-study family: every answer is a verbatim copy of (or computed
from) high-entropy context text, so stage 2 sees many exact-token-identity targets. Subtypes (:data:`SUBTYPES`, equal
shares): ``span`` (repeat a paragraph), ``table`` (id lookup), ``log`` (grep a request id), ``chain`` (variable
tracking), ``freq`` (top-10 tags). Deterministic per caller-seeded ``random.Random``; no benchmark or RULER phrasing
(:data:`BANNED`); :func:`verify` re-derives every gold from the final context.
"""

from __future__ import annotations

import base64
import json
import math
import random
import re
import uuid
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from kvt.data import retrieval_gen as RG

__all__ = ["BANNED", "PHRASINGS", "SUBTYPES", "CopyTask", "insert_blocks", "make_task", "plan", "span_task", "verify"]

SUBTYPES = ("span", "table", "log", "chain", "freq")
BANNED = (*RG.BANNED, "most common words", "appear most often", "numbered list", "variable assignment",
          "track the chain", "hidden in the following", "provided text", "top 10 words")
SPAN_TOKENS = (60, 300)          # a span paragraph's receiver tokens
SPAN_WORDS = 8                   # words of the paragraph quoted in the question
SIZES = {"table": (20, 200), "log": (20, 160), "freq": (300, 2000)}   # rows / lines / tags: (min, max draw)
BLOCK_SHARE = 0.6                # a sized block takes at most this share of (target - question overhead)
CHAIN_VARS = (3, 7)              # variables in the asked chain (then the literal)

Count = Callable[[str], int]

# -- phrasings
PHRASINGS: dict[str, dict[str, tuple[str, ...]]] = {
    "span": {
        "question": ('Repeat exactly the paragraph of the text above that begins with "{start}". Copy it word for '
                     "word, from its first word to its last, and write nothing else.",
                     'Find the paragraph in the text above that starts with "{start}" and reproduce it verbatim and '
                     "in full, with no other text.",
                     'Copy out, exactly as written, the whole paragraph beginning "{start}". Output only that '
                     "paragraph."),
    },
    "table": {
        "caption": ("Export of table {name} ({fmt}, {n} rows):", "Contents of the {name} registry ({n} records):",
                    "Dump of {name} ({n} entries):"),
        "question": ("Look up these ids in the {name} table above and give the {col} of each: {ids}. Answer with one "
                     "line per id, in the order given, formatted as `id: {col}`.",
                     "For each of the following ids, find its row in the {name} table above and report its {col}: "
                     "{ids}. Write one `id: {col}` line per id, in this order, and nothing else."),
    },
    "log": {
        "caption": ("Excerpt from the {svc} service log:", "Log lines captured on host {host}:",
                    "Raw log output of {svc} ({n} lines):"),
        "question": ("Print every line of the log above whose request id is {rid}, exactly as written and in their "
                     "original order. Output nothing else.",
                     "Copy all log lines with request id {rid} from the text above, verbatim, one per line, in the "
                     "order they appear."),
    },
    "chain": {
        "question": ("Resolve the final value of {start}: follow its references through the assignments in the text "
                     "above until you reach a literal value. Answer with the whole chain in the form "
                     "`{start} -> ... -> value`.",
                     "{start} is defined in terms of other settings in the text above. Follow the references to the "
                     "end and write the names in order followed by the final value, separated by ` -> `, and nothing "
                     "else."),
        "shell_link": ('export {a}="${{{b}}}"',), "shell_final": ('export {a}="{value}"',),
        "dotenv_link": ("{a}=${{{b}}}",), "dotenv_final": ("{a}={value}",),
        "make_link": ("{a} := $({b})",), "make_final": ("{a} := {value}",),
    },
    "freq": {
        "caption": ("Tags recorded for the {name} batch ({n} entries):", "Tag stream of the {name} crawl:",
                    "Labels emitted by job {name}:"),
        "question": ("Which 10 tags occur most frequently in the {name} tag list above? List them from most to least "
                     "frequent, one per line, as `tag: count`.",
                     "Count the tags in the {name} tag list above and give the 10 most frequent ones with their "
                     "counts, highest count first, one `tag: count` per line."),
    },
}
_CHAIN_RE = {
    "shell": (re.compile(r'^export (\w+)="\$\{(\w+)\}"$'), re.compile(r'^export (\w+)="([^"$]+)"$')),
    "dotenv": (re.compile(r"^(\w+)=\$\{(\w+)\}$"), re.compile(r"^(\w+)=([^$\s]+)$")),
    "make": (re.compile(r"^(\w+) := \$\((\w+)\)$"), re.compile(r"^(\w+) := ([^$\s]+)$")),
}
_B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
_HEX = "0123456789abcdef"
_ALNUM = "abcdefghijklmnopqrstuvwxyz0123456789"
_COLS = ("token", "checksum", "secret", "digest", "api_key", "serial")
_EXTRA = (("status", ("active", "revoked", "pending", "expired")), ("region", ("eu-west", "us-east", "ap-south",
                                                                                "sa-east")),
          ("tier", ("free", "pro", "team", "enterprise")))
_SVC = ("auth", "billing", "gateway", "search", "ingest", "notify", "ledger", "media", "scheduler", "profile")
_LEVELS = ("INFO", "INFO", "INFO", "DEBUG", "WARN", "ERROR")
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_DAYS_IN = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)
_RES = ("orders", "users", "invoices", "files", "sessions", "reports", "devices", "tickets")
_PREFIX = ("CFG", "ENV", "APP", "SVC", "BUILD", "DEPLOY", "RUN")


def _cap(s: str) -> str:
    return s[:1].upper() + s[1:]


def high_entropy(rng: random.Random, kind: str) -> str:
    """``uuid`` | ``hex`` (16 / 24 / 32 chars) | ``base64`` (12 / 16 / 20 chars, no padding) | ``number`` (7-12 digits)."""
    if kind == "uuid":
        return str(uuid.UUID(bytes=rng.randbytes(16), version=4))
    if kind == "hex":
        return rng.randbytes(rng.choice((8, 12, 16))).hex()
    if kind == "base64":
        return base64.b64encode(rng.randbytes(rng.choice((9, 12, 15)))).decode()
    if kind == "number":
        return str(rng.randrange(1, 10)) + "".join(str(rng.randrange(10)) for _ in range(rng.randrange(6, 12)))
    raise ValueError(kind)


_ALPHABET = {"uuid": _HEX, "hex": _HEX, "base64": _B64, "number": "0123456789", "ident": _ALNUM}


def lookalike(rng: random.Random, s: str, taken: set[str], kind: str, lo: int = 0) -> str:
    """``s`` with one alphanumeric character at a position >= ``lo`` replaced by another of ``kind``'s alphabet, not
    in ``taken`` (added)."""
    al = _ALPHABET[kind]
    idx = [i for i in range(lo, len(s)) if s[i] in al]
    for _ in range(200):
        i = rng.choice(idx)
        out = s[:i] + rng.choice([x for x in al if x != s[i]]) + s[i + 1:]
        if out not in taken:
            taken.add(out)
            return out
    raise RuntimeError(f"no look-alike of {s!r}")


def _fresh(rng: random.Random, kind: str, taken: set[str]) -> str:
    while True:
        v = high_entropy(rng, kind)
        if v not in taken:
            taken.add(v)
            return v


def _word(rng: random.Random, taken: set[str], syllables: Sequence[int] = (2, 2, 3)) -> str:
    while True:
        w = "".join(rng.choice(RG._SYL) for _ in range(rng.choice(syllables)))
        if w not in taken and len(w) >= 4:
            taken.add(w)
            return w


@dataclass
class CopyTask:
    """The blocks inserted into the haystack (none for ``span``), the question and the generator's gold answer
    (the stage-2 target is the receiver's own answer)."""

    subtype: str
    blocks: list[str]
    question: str
    gold: str
    sep: str = "\n"                  # "\n\n": blank line around a multi-line block
    detail: dict[str, Any] = field(default_factory=dict)


# -- generators
def _table(rng: random.Random, size: int) -> CopyTask:
    taken: set[str] = set()
    name = f"{_word(rng, taken)}_{rng.choice(_ALNUM)}{rng.choice(_ALNUM)}"
    fmt = rng.choice(("csv", "json"))
    id_kind = rng.choice(("uuid", "hex", "base64"))
    val_kind = rng.choice(("uuid", "hex", "base64", "number"))
    col = rng.choice(_COLS)
    extra, extra_vals = rng.choice(_EXTRA)
    n_q = rng.randint(3, 8)
    asked = [_fresh(rng, id_kind, taken) for _ in range(n_q)]
    ids = list(asked)
    for a in asked:                                    # look-alikes of the asked ids
        if rng.random() < 0.7 and len(ids) < size:
            ids.append(lookalike(rng, a, taken, id_kind))
    n_look = len(ids) - n_q
    while len(ids) < max(size, n_q):
        ids.append(_fresh(rng, id_kind, taken))
    vals = {i: _fresh(rng, val_kind, taken) for i in ids}
    ex = {i: rng.choice(extra_vals) for i in ids}
    rng.shuffle(ids)
    if fmt == "csv":
        body = f"id,{extra},{col}\n" + "\n".join(f"{i},{ex[i]},{vals[i]}" for i in ids)
    else:
        body = "[\n" + ",\n".join("  " + json.dumps({"id": i, extra: ex[i], col: vals[i]}) for i in ids) + "\n]"
    cap = rng.choice(PHRASINGS["table"]["caption"]).format(name=name, fmt=fmt.upper(), n=len(ids))
    order = list(asked)
    rng.shuffle(order)
    q = rng.choice(PHRASINGS["table"]["question"]).format(name=name, col=col, ids=", ".join(order))
    gold = "\n".join(f"{i}: {vals[i]}" for i in order)
    return CopyTask("table", [cap + "\n" + body], q, gold, "\n\n",
                    {"format": fmt, "id_kind": id_kind, "value_kind": val_kind, "rows": len(ids), "asked": order,
                     "lookalikes": n_look,
                     "column": col, "values": {i: vals[i] for i in order}})


def _timestamps(rng: random.Random, n: int) -> list[tuple[int, int, int, int, int, int, int]]:
    """``n`` strictly increasing (year, month index, day, h, min, s, ms) within one day."""
    y, mo = rng.randrange(2021, 2027), rng.randrange(12)
    day = rng.randrange(_DAYS_IN[mo])
    t = rng.randrange(0, 5 * 3600 * 1000)        # ms since midnight; leaves room so all lines stay within the day
    out = []
    for _ in range(n):
        t += rng.choice((rng.randrange(1, 900), rng.randrange(900, 20_000), rng.randrange(20_000, 400_000)))
        assert t < 86_400_000
        h, rem = divmod(t, 3_600_000)
        mi, rem = divmod(rem, 60_000)
        s, msec = divmod(rem, 1000)
        out.append((y, mo, day + 1, h, mi, s, msec))
    return out


def _message(rng: random.Random, taken: set[str]) -> str:
    k = rng.randrange(8)
    if k == 0:
        return (f"{rng.choice(('GET', 'POST', 'PUT', 'DELETE'))} /api/v{rng.randint(1, 3)}/{rng.choice(_RES)}/"
                f"{rng.randrange(10_000, 99_999)} {rng.choice((200, 200, 201, 204, 404, 409, 500))} "
                f"{rng.randrange(2, 2400)}ms")
    if k == 1:
        return f"cache miss for key {rng.randbytes(6).hex()}"
    if k == 2:
        return f"retrying upstream {_word(rng, taken)}-{rng.randrange(1, 40)}.internal (attempt {rng.randint(2, 5)})"
    if k == 3:
        return (f"user {_word(rng, taken)} signed in from {rng.randrange(10, 223)}.{rng.randrange(256)}."
                f"{rng.randrange(256)}.{rng.randrange(1, 255)}")
    if k == 4:
        return (f"payment {high_entropy(rng, 'base64')} declined: "
                f"{rng.choice(('insufficient funds', 'card expired', 'risk score too high', 'issuer timeout'))}")
    if k == 5:
        return f"job {rng.randbytes(4).hex()} finished in {rng.randrange(1, 900)}.{rng.randrange(10)}s"
    if k == 6:
        return f"queue {_word(rng, taken)} depth {rng.randrange(0, 5000)} (lag {rng.randrange(0, 120)}s)"
    return f"wrote {rng.randrange(1, 4096)} rows to shard {rng.randrange(0, 64)}"


def _log(rng: random.Random, size: int) -> CopyTask:
    taken: set[str] = set()
    fmt = rng.choice(("iso", "clf", "kv"))
    svcs = rng.sample(_SVC, rng.randint(2, 4))
    host = f"{_word(rng, taken)}-{rng.randrange(1, 99):02d}"
    rid = _fresh(rng, "uuid", taken)
    decoy = rid[:19] + _fresh(rng, "uuid", taken)[19:]           # same first 19 characters (three groups)
    n = max(size, 12)
    m, d = rng.randint(2, 6), rng.randint(1, 3)
    seq = [rid] * m + [decoy] * d
    while len(seq) < n:                                           # other requests, 1-4 lines each
        seq += [_fresh(rng, "uuid", taken)] * rng.randint(1, 4)
    rng.shuffle(seq)
    lines = []
    for r, (y, mo, day, h, mi, s, ms) in zip(seq, _timestamps(rng, len(seq)), strict=True):
        lvl, svc, msg = rng.choice(_LEVELS), rng.choice(svcs), _message(rng, taken)
        if fmt == "iso":
            lines.append(f"{y}-{mo + 1:02d}-{day:02d}T{h:02d}:{mi:02d}:{s:02d}.{ms:03d}Z {lvl:<5} [{svc}] "
                         f"request_id={r} {msg}")
        elif fmt == "clf":
            lines.append(f"[{day:02d}/{_MONTHS[mo]}/{y}:{h:02d}:{mi:02d}:{s:02d} +0000] {lvl} {svc} rid={r} {msg}")
        else:
            lines.append(f"ts={y}-{mo + 1:02d}-{day:02d}T{h:02d}:{mi:02d}:{s:02d}.{ms:03d}Z level={lvl.lower()} "
                         f'svc={svc} req={r} msg="{msg}"')
    cap = rng.choice(PHRASINGS["log"]["caption"]).format(svc=svcs[0], host=host, n=len(lines))
    q = rng.choice(PHRASINGS["log"]["question"]).format(rid=rid)
    gold = "\n".join(x for x in lines if rid in x)
    return CopyTask("log", [cap + "\n" + "\n".join(lines)], q, gold, "\n\n",
                    {"format": fmt, "lines": len(lines), "request_id": rid, "lookalike_id": decoy, "matches": m,
                     "lookalike_lines": d})


def _chain(rng: random.Random, size: int | None = None) -> CopyTask:
    taken: set[str] = set()
    style = rng.choice(("shell", "dotenv", "make"))
    pre = rng.choice(_PREFIX)
    val_kind = rng.choice(("uuid", "hex", "base64", "number"))

    def var() -> str:
        while True:
            v = pre + "_" + "".join(rng.choice(_ALNUM) for _ in range(rng.randint(3, 6)))
            if v not in taken:
                taken.add(v)
                return v

    def chain(n_vars: int, first: str | None = None) -> tuple[list[str], str, list[str]]:
        nodes = [first or var()] + [var() for _ in range(n_vars - 1)]
        value = _fresh(rng, val_kind, taken)
        link, final = PHRASINGS["chain"][f"{style}_link"][0], PHRASINGS["chain"][f"{style}_final"][0]
        lines = [link.format(a=a, b=b) for a, b in zip(nodes, nodes[1:])] + [final.format(a=nodes[-1], value=value)]
        return nodes, value, lines

    nodes, value, lines = chain(rng.randint(*CHAIN_VARS))
    recs = list(lines)
    distract = []
    for j in range(rng.randint(2, 4)):
        first = lookalike(rng, rng.choice(nodes), taken, "ident", lo=len(pre) + 1) if j == 0 else None
        dn, dv, dl = chain(rng.randint(2, 5), first)
        recs += dl
        distract.append({"vars": dn, "value": dv})
    rng.shuffle(recs)
    q = rng.choice(PHRASINGS["chain"]["question"]).format(start=nodes[0])
    return CopyTask("chain", recs, q, " -> ".join([*nodes, value]), "\n",
                    {"style": style, "vars": len(nodes), "references": len(nodes) - 1, "value_kind": val_kind,
                     "chain": nodes, "value": value, "distractor_chains": distract})


def _freq(rng: random.Random, size: int) -> CopyTask:
    taken: set[str] = set()
    name = _word(rng, taken) + "-" + str(rng.randrange(10, 99))
    kind = rng.choice(("word", "ident"))
    v = rng.randint(25, 70)
    tags: list[str] = []
    while len(tags) < v:
        if kind == "word":
            t = _word(rng, taken)
        else:
            a, b = _word(rng, set(), (1, 2)), _word(rng, set(), (1, 2))
            t = f"{a}_{b}" if rng.random() < 0.5 else a + _cap(b)
            if t in taken:
                continue
            taken.add(t)
        tags.append(t)
    s = rng.uniform(0.9, 1.3)
    w = [1 / (i + 1) ** s for i in range(v)]
    tot = sum(w)
    counts = [max(1, round(size * x / tot)) for x in w]
    for i in range(10, -1, -1):                                   # the top 11 strictly decreasing: a unique answer
        counts[i] = max(counts[i], counts[i + 1] + 1)
    seq = [t for t, c in zip(tags, counts, strict=True) for _ in range(c)]
    rng.shuffle(seq)
    per = rng.randint(10, 16)
    sep = rng.choice((" ", ", "))
    body = "\n".join(sep.join(seq[i:i + per]) for i in range(0, len(seq), per))
    cap = rng.choice(PHRASINGS["freq"]["caption"]).format(name=name, n=len(seq))
    q = rng.choice(PHRASINGS["freq"]["question"]).format(name=name)
    gold = "\n".join(f"{t}: {c}" for t, c in zip(tags[:10], counts[:10], strict=True))
    return CopyTask("freq", [cap + "\n" + body], q, gold, "\n\n",
                    {"kind": kind, "vocab": v, "tags": len(seq), "zipf_s": round(s, 3), "per_line": per, "sep": sep,
                     "top11": dict(zip(tags[:11], counts[:11], strict=True))})


def make_task(subtype: str, rng: random.Random, size: int | None = None) -> CopyTask:
    """The task of one table / log / chain / freq row (``size`` = rows / lines / tags; chain ignores it). ``span``
    needs the haystack: :func:`span_task`."""
    gen = {"table": _table, "log": _log, "chain": _chain, "freq": _freq}
    if subtype not in gen:
        raise ValueError(f"make_task: {subtype!r} (span rows: span_task)")
    if subtype != "chain" and size is None:
        raise ValueError(f"make_task {subtype}: a size is required")
    return gen[subtype](rng, size)  # type: ignore[arg-type]


# -- span
def paragraphs(text: str) -> list[tuple[int, str]]:
    """(char offset, stripped line) of every non-empty line of ``text``."""
    out, pos = [], 0
    for line in text.split("\n"):
        s = line.strip()
        if s:
            out.append((pos + line.index(s), s))
        pos += len(line) + 1
    return out


def span_task(rng: random.Random, context: str, count: Count, lo: int = SPAN_TOKENS[0],
              hi: int = SPAN_TOKENS[1]) -> CopyTask | None:
    """A verbatim-span task on ``context``: a non-last line of ``lo``..``hi`` tokens whose opening words and text are
    unique in the context and quote-safe; None when there is none."""
    paras = paragraphs(context)
    cands = []
    for off, p in paras[:-1]:
        words = p.split()
        if len(words) < 2 * SPAN_WORDS:
            continue
        start = " ".join(words[:SPAN_WORDS])
        if not p.startswith(start) or '"' in start or context.count(start) != 1 or context.count(p) != 1:
            continue
        if any(b in start.lower() for b in BANNED):
            continue
        n = count(p)
        if lo <= n <= hi:
            cands.append((off, p, start, n))
    if not cands:
        return None
    off, p, start, n = rng.choice(cands)
    q = rng.choice(PHRASINGS["span"]["question"]).format(start=start)
    return CopyTask("span", [], q, p, "\n", {"start": start, "offset": off, "span_tokens": n,
                                            "candidates": len(cands)})


# -- sizing
def plan(subtype: str, rng: random.Random, block_seed: int, target: int, count: Count, overhead: Count,
         min_hay: int) -> tuple[CopyTask, int, bool, int, int]:
    """(task, target, raised, haystack need, size) of a sized row: size drawn from :data:`SIZES`, shrunk 15% at a time
    until its blocks fit :data:`BLOCK_SHARE`; ``target`` raised when it cannot also hold ``min_hay`` haystack tokens."""
    lo, hi = SIZES.get(subtype, (0, 0))
    size = rng.randint(lo, hi) if hi else 0
    while True:
        task = make_task(subtype, random.Random(block_seed), size or None)
        over = overhead(task.question)
        blk = sum(count(b) for b in task.blocks) + 2 * len(task.blocks)
        if not hi or size <= lo or blk <= BLOCK_SHARE * (target - over):
            break
        size = max(lo, int(size * 0.85))
    need = target - over - blk
    raised = need < min_hay
    if raised:
        need, target = min_hay, over + blk + min_hay
    return task, target, raised, need, size


# -- insertion
def insert_blocks(text: str, blocks: Sequence[str], fracs: Sequence[float], sep: str = "\n") -> tuple[str, list[int]]:
    """``text`` with block i on its own lines at the boundary nearest ``fracs[i]`` of the way through (``sep`` "\\n\\n"
    adds blank lines). Returns (text, char offset of each block)."""
    bs = RG.boundaries(text)
    at: dict[int, list[int]] = {}
    for i, f in enumerate(fracs):
        at.setdefault(bs[min(len(bs) - 1, round(f * (len(bs) - 1)))], []).append(i)
    out, offs, prev = "", [0] * len(blocks), 0
    for b in sorted(at):
        seg = text[prev:b]
        if 0 < b < len(text) and text[b - 1] != "\n":
            seg = seg.rstrip(" ")
        out += seg
        for i in at[b]:
            if out and not out.endswith("\n"):
                out += "\n"
            if sep == "\n\n" and out and not out.endswith("\n\n"):
                out += "\n"
            offs[i] = len(out)
            out += blocks[i] + sep
        prev = b
    rest = text[prev:]
    if sep == "\n\n" and out.endswith("\n\n"):
        rest = rest.lstrip("\n")
    return out + rest, offs


# -- checks
def banned_in(task: CopyTask) -> list[str]:
    """The banned phrases in the task's generated text (blocks + question)."""
    text = " ".join([*task.blocks, task.question]).lower()
    return [b for b in BANNED if b in text]


def verify(context: str, task: CopyTask) -> list[str]:
    """Problems (empty = ok) found re-deriving the gold from ``context`` alone."""
    bad: list[str] = []
    if any(context.count(b) != 1 for b in task.blocks):
        bad.append("a block is missing or repeated")
    lines = context.split("\n")
    if task.subtype == "span":
        if context.count(task.gold) != 1 or context.count(task.detail["start"]) != 1:
            bad.append("span or its start not exactly once")
        if not task.gold.startswith(task.detail["start"]) or task.detail["start"] not in task.question:
            bad.append("span start does not open the span / is not quoted")
    elif task.subtype == "table":
        for g in task.gold.split("\n"):
            i, v = g.split(": ", 1)
            hits = [x for x in lines if i in x]
            if len(hits) != 1 or v not in hits[0]:
                bad.append(f"id {i}: not on exactly one line with its value")
    elif task.subtype == "log":
        rid = task.detail["request_id"]
        hits = [x for x in lines if rid in x]
        if "\n".join(hits) != task.gold or not 2 <= len(hits) <= 6:
            bad.append("grep of the request id differs from the gold")
    elif task.subtype == "chain":
        link, final = _CHAIN_RE[task.detail["style"]]
        defs: dict[str, list[tuple[str, str]]] = {}
        for x in lines:
            m = link.match(x)
            if m:
                defs.setdefault(m[1], []).append(("ref", m[2]))
                continue
            m = final.match(x)
            if m:
                defs.setdefault(m[1], []).append(("lit", m[2]))
        cur, path = task.detail["chain"][0], [task.detail["chain"][0]]
        for _ in range(64):
            d = defs.get(cur, [])
            if len(d) != 1:
                bad.append(f"{cur}: defined {len(d)} times")
                break
            kind, x = d[0]
            path.append(x)
            if kind == "lit":
                break
            cur = x
        if " -> ".join(path) != task.gold:
            bad.append("chain re-resolved from the context differs from the gold")
    elif task.subtype == "freq":
        blk = task.blocks[0]
        c = Counter(t for row in blk.split("\n")[1:] for t in row.split(task.detail["sep"]))
        top = c.most_common(11)
        if len({n for _, n in top}) != len(top):
            bad.append("top-11 counts not distinct")
        if "\n".join(f"{t}: {n}" for t, n in top[:10]) != task.gold:
            bad.append("tag counts re-counted from the block differ from the gold")
    else:
        bad.append(f"unknown subtype {task.subtype}")
    return bad


def log_uniform(rng: random.Random, lo: float, hi: float) -> int:
    """``round(2 ** U(log2 lo, log2 hi))`` (one draw of ``rng``)."""
    a, b = math.log2(lo), math.log2(hi)
    return int(round(2 ** (a + (b - a) * rng.random())))
