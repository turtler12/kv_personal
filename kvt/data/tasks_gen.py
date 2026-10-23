"""Located-detail tasks over ORDINARY documents for the ``tasks`` self-study family (``kvt.data.selfstudy_build build
--add-family tasks``): the generalisation of the ``copy`` family. Nothing is inserted: every question is about a
detail that a script can locate in a natural code repo / MeetingBank meeting / FineWeb page / AM-Qwen3 chat
transcript (the stage-1 source families), and its answer depends on choosing that one detail over look-alikes,
keeping its ORDER, binding it to a distant label, or covering every position. The stage-2 target stays the
receiver's own answer; the gold here is for checks and diagnostics only.

Subtypes (:data:`SUBTYPES`; the 10th, ``carry``, is copy's table / log rows taken verbatim by the builder):

* ``next``: the line (code) / sentence (other sources) right after (70%) or before (30%) a quoted unique anchor.
* ``span``: a whole paragraph given its first 8 words (``copy_gen`` span rule), or a whole ``def`` / ``class`` of a
  named file, verbatim.
* ``kth``: the line / sentence holding the k-th occurrence (from the start or the end; first / last) of a natural
  recurring term (3-9 occurrences, each in its own unit).
* ``turn``: a meeting speaker's k-th turn / who spoke before it; my k-th chat message / your reply to it.
* ``order``: which of two quoted units comes first; put 4-6 quoted units in document order.
* ``count``: a term's count + its lines; top-5 identifiers of a file; turns per speaker; every year mentioned;
  every function a file defines.
* ``xref``: where a function is defined; every caller of a function; what an import alias refers to; who said a
  sentence (+ the sentence before it).
* ``locate``: file + enclosing def / class of a code line; speaker + turn ordinal of a meeting sentence; paragraph
  number + first sentence of a web sentence.
* ``chatrecall``: in a transcript of several AM-Qwen3 chats, the reply to the k-th request of a category.

**Chat contexts** (lily-merge 2026-10-23, decision 6b): the receiver sees a chat-sourced row as REAL prior turns in
its own chat format (the row's ``messages``; ``kvt.models.chat.conversation_ids``), the question as a new final user
turn. The plain role-labelled transcript (:func:`plain_conversation`, :func:`messages`) is kept ONLY to generate and
verify golds: every message ``"User: " + content`` / ``"Assistant: " + content`` (content stripped), messages and
packed conversations joined by one blank line (:data:`CHAT_SEP`), an assistant message's ``<think>...</think>``
reasoning block left out (golds quote final answers; the stored messages keep the reasoning, which each receiver's
template drops or keeps). The labels are not part of what the receiver sees, so a chat context's quotable units
(:func:`units_of`) are its sentences WITHOUT a leading role label, and :func:`chat_messages` (the transcript's messages)
must equal the stored messages' roles and contents. A conversation is not used when a message is empty, holds a line
starting ``User:`` / ``Assistant:`` (the transcript must parse back unambiguously), any chat markup of any model
(:data:`CHAT_MARKUP`), an unclosed think block, or a role other than user / assistant.

Every generator has the signature ``(rng, context, src, u_pos, count, **opts) -> Task | None`` and works on the FINAL
(cut) context; :func:`verify` re-derives the gold from the context and the task's ``detail`` alone. Quotes are
unique in the context and never come from the last line (the cut may end inside it); absent variants quote a
one-word edit that is checked to be absent. No benchmark wording: :data:`BANNED` (copy's list + RULER / MRCR /
LongBench v2 template phrases) is asserted on every question by the builder.
"""

from __future__ import annotations

import builtins
import keyword
import random
import re
from bisect import bisect_right
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from kvt.data import copy_gen as CG

__all__ = ["BANNED", "CHAT_LABELS", "CHAT_SEP", "PHRASINGS", "SUBTYPES", "Task", "banned_in", "chat_messages",
           "generate", "messages", "phrasing_ngrams", "plain_conversation", "verify"]

SUBTYPES = ("next", "span", "kth", "turn", "order", "count", "xref", "locate", "chatrecall", "carry")
GENERATED = SUBTYPES[:-1]
SOURCES = ("code", "dialogue", "web", "chat")
BANNED = (*CG.BANNED, "prepend", "1 of 2", "(1 of", "randomly generated", "special magic", "what are all the",
          "needle", "memorize", "variable", "track the", "common words", "frequently appearing", "passage count",
          "based on the long texts", "the following are given passages", "answer the question based on the given "
          "passages")
ANCHOR_TOKENS = (5, 40)           # next / order / locate quotes: receiver tokens
NEIGHBOUR_MAX = 400               # next: the gold unit's tokens at most
SPAN_CODE_TOKENS = (60, 800)
TURN_TOKENS = (5, 600)
REPLY_TOKENS = {"turn": (30, 800), "chatrecall": (100, 900)}
GOLD_MAX = 900                    # any gold at most this many receiver tokens
LOOKALIKE_JACCARD = 0.5
TAIL_POS = 0.85                   # kth / turn / chatrecall: from this u_pos on, a gold without a later look-alike is allowed
CAT_PHRASE = {"math": "solve a math problem", "code": "solve a programming problem",
              "science": "answer a science question"}
CHAT_LABELS = {"user": "User: ", "assistant": "Assistant: "}   # the plain chat transcript format (module docstring)
CHAT_SEP = "\n\n"
CHAT_MARKUP = ("<|", "|>", "<think>", "</think>", "[INST]", "[/INST]", "<start_of_turn>", "<end_of_turn>", "<s>",
               "</s>", "<bos>", "<eos>")     # chat-template markup of any model: a conversation holding one is dropped

Count = Callable[[str], int]

# ---------------------------------------------------------------------------------------------------- phrasings
PHRASINGS: dict[str, dict[str, tuple[str, ...]]] = {
    "next": {
        "forward": ("Quote the {unit} that comes immediately after {qa} in the {doc} above.",
                    "In the {doc} above, which {unit} directly follows {qa}? Copy it exactly.",
                    "Find {qa} above and write out the very next {unit}, word for word."),
        "backward": ("Quote the {unit} that comes immediately before {qa} in the {doc} above.",
                     "Which {unit} directly precedes {qa} above? Copy it exactly."),
    },
    "span_code": {
        "question": ("Reproduce the full definition of `{name}` from {path} exactly as written, including decorators "
                     "and body.",
                     "Copy out `{name}` as defined in {path}, verbatim, and nothing else.",
                     "Write out the source of `{name}` ({path}) character for character."),
    },
    "kth": {
        "start": ("The term `{w}` appears several times in the {doc} above. Quote the full {unit} containing its {ord} "
                  "occurrence, counting from the start.",
                  "Copy the {unit} where \"{w}\" is mentioned for the {ord} time in the {doc} above."),
        "end": ("Counting from the end of the {doc} above, find the {ord} occurrence of \"{w}\" and copy the {unit} it "
                "is in.",),
        "edge": ("Quote the {unit} with the {edge} mention of \"{w}\" in the {doc} above.",),
    },
    "turn": {
        "said": ("Quote in full what {speaker} said the {ord} time they spoke in the meeting above.",
                 "Repeat {speaker}'s {ord} turn exactly as transcribed."),
        "before": ("Who spoke immediately before {speaker}'s {ord} turn, and what did they say? Quote it.",),
        "my": ("What was my {ord} message in this conversation? Repeat it exactly.",),
        "reply": ("Repeat, word for word, your answer to my {ord} message.",),
    },
    "order": {
        "pair": ("Which of these two passages appears earlier in the {doc} above? A: {qa} B: {qb}. Answer A or B, then "
                 "quote it.",
                 "Of {qa} and {qb}, which comes first in the {doc}? Reply with the one that comes first."),
        "sort": ("The following {n} {units} all occur in the {doc} above, shuffled:\n{list}\nRewrite them in the order "
                 "they appear, one per line.",
                 "Sort these excerpts by where they occur above, earliest first:\n{list}",
                 "Put the quoted {units} below into document order.\n{list}"),
    },
    "count": {
        "term": ("How many times does the exact word `{w}` occur in the {doc} above? Give the number, then list each "
                 "{unit} containing it, in order.",),
        "topids": ("List the five identifiers used most often in {path}, with counts, most frequent first, as "
                   "`name: count`.",),
        "speakers": ("How many turns does each speaker take in the meeting above? One `speaker: turns` line per "
                     "speaker, in order of first appearance.",),
        "years": ("List every year the text mentions, in order of first mention, without repeats.",),
        "defs": ("List every function defined in {path}, in the order they are defined, one name per line.",),
    },
    "xref": {
        "defof": ("Which file defines `{f}`? Give the path and quote its definition line.",
                  "`{f}` is used in {path_x}. Where is it defined? Quote the line."),
        "callers": ("List every function or method in the code above that calls `{g}`, as `path: name`, one per "
                    "line.",),
        "alias": ("`{a}` is an alias in the code above. Which module or object does it refer to? Quote the import "
                  "line.",),
        "whosaid": ("Who said {qa} in the meeting above? Name the speaker and quote the sentence just before it.",),
    },
    "locate": {
        "code": ("In which file, and inside which function or class, does the line `{line}` appear? Answer as "
                 "`path: enclosing name` (or `path: module level`).",
                 "Name the file that contains this line and the function it is in: `{line}`."),
        "dialogue": ("Which speaker said {qa}, and in which of their turns (first, second, ...)?",),
        "web": ("In which paragraph of the text above (counting from 1) does {qa} appear? Give the number and that "
                "paragraph's first sentence.",),
    },
    "chatrecall": {
        "question": ("Repeat, word for word, the reply you gave to my {ord} request to {cat}.",
                     "Earlier I asked you to {cat} more than once. Copy exactly your answer to the {ord} of those "
                     "requests.",
                     "Go back to the {ord} time I asked you to {cat}, and reproduce your reply in full, unchanged."),
        "end": ("Of my requests to {cat}, take the {ord} counting from the most recent and write out your answer to "
                "it verbatim.",),
    },
    "clause": {
        "output": ("", " Output only that {unit}.", " Answer with the quote alone."),
        "absent": (" If that text does not occur above, say so.",),
        "absent_kth": (" If there is no such occurrence, say so.",),
    },
}
ABSENT_GOLD = {"next": "That {unit} does not occur in the {doc} above.",
               "kth": "There is no {ord} occurrence: \"{w}\" occurs only {n} times in the {doc} above.",
               "order": "{missing} does not occur in the {doc} above; {present} does.",
               "whosaid": "That sentence does not occur in the meeting above."}
_ORD = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth", "ninth", "tenth", "eleventh",
        "twelfth")
_STOP = frozenset("""that this with from have they will would there their which about were been what when your more
also into than then them some only other just like such these those very must should could where while after before
being does each most many over under upon here said says speaker thank thanks okay yeah because through between
again against same both whom whose itself myself ourselves yourself themselves within without among across every
even ever still well make made much here there""".split())
_CODE_SKIP = frozenset(keyword.kwlist) | frozenset(dir(builtins)) | frozenset(("self", "cls", "args", "kwargs"))


def ordinal(rng: random.Random, k: int) -> str:
    if k <= len(_ORD) and rng.random() < 0.6:
        return _ORD[k - 1]
    suf = "th" if 10 <= k % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(k % 10, "th")
    return f"{k}{suf}"


def ord_word(k: int) -> str:
    return _ORD[k - 1] if k <= len(_ORD) else f"{k}th"


def banned_in(text: str) -> list[str]:
    low = text.lower()
    return [b for b in BANNED if b in low]


def phrasing_ngrams(n: int = 8) -> set[tuple[str, ...]]:
    """Word n-grams of the literal parts of every phrasing (placeholders split them), lower case."""
    out: set[tuple[str, ...]] = set()
    for group in PHRASINGS.values():
        for ts in group.values():
            for t in ts:
                for part in re.split(r"\{[^}]*\}", t):
                    w = re.findall(r"[a-z0-9']+", part.lower())
                    out |= {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
    for t in ABSENT_GOLD.values():
        for part in re.split(r"\{[^}]*\}", t):
            w = re.findall(r"[a-z0-9']+", part.lower())
            out |= {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
    return out


@dataclass
class Task:
    """One generated question about a context. ``pos`` = the relative char position of the located detail
    (position-bearing subtypes), ``absent`` = the quoted text was edited to be absent, ``quoted`` = the question
    quotes context text (the absent-variant population), ``lookalike_after`` = a look-alike of the gold (same term /
    category / speaker) occurs after it."""

    subtype: str
    source: str
    question: str
    gold: str
    detail: dict[str, Any] = field(default_factory=dict)
    pos: float | None = None
    absent: bool = False
    quoted: bool = False
    lookalike_after: bool | None = None


# ---------------------------------------------------------------------------------------------------- parsing
@dataclass(frozen=True)
class Unit:
    off: int          # char offset of ``text`` in the context
    text: str         # stripped
    line: int         # line index (context.split("\n"))


_SENT = re.compile(r"(?:(?<=[.!?])|(?<=[.!?][\"”')\]]))\s+(?=[\"“(\[]?[A-Z0-9])")
_MARKUP = ("<|", "<think>", "</think>")


def _lines(ctx: str) -> tuple[list[str], list[int]]:
    lines = ctx.split("\n")
    offs, p = [], 0
    for ln in lines:
        offs.append(p)
        p += len(ln) + 1
    return lines, offs


def code_lines(ctx: str) -> list[Unit]:
    lines, offs = _lines(ctx)
    out = []
    for i, ln in enumerate(lines):
        s = ln.strip()
        if s:
            out.append(Unit(offs[i] + ln.index(s), s, i))
    return out


def sentences(ctx: str) -> list[Unit]:
    lines, offs = _lines(ctx)
    out = []
    for i, ln in enumerate(lines):
        start = 0
        cuts = [m for m in _SENT.finditer(ln)]
        for j in range(len(cuts) + 1):
            end = cuts[j].start() if j < len(cuts) else len(ln)
            seg = ln[start:end]
            s = seg.strip()
            if s:
                out.append(Unit(offs[i] + start + seg.index(s), s, i))
            if j < len(cuts):
                start = cuts[j].end()
    return out


def units_of(ctx: str, src: str) -> list[Unit]:
    """The quotable units: code lines, else sentences; a chat transcript's sentences lose a leading role label (the
    receiver sees real turns, never the labels: module doc)."""
    if src == "code":
        return code_lines(ctx)
    if src != "chat":
        return sentences(ctx)
    heads = {m.start(): m.end() for m in _ROLE_HEAD.finditer(ctx)}      # label start -> content start
    out = []
    for u in sentences(ctx):
        if u.off in heads:
            rest = u.text[heads[u.off] - u.off:]
            t = rest.strip()
            if not t:
                continue
            u = Unit(u.off + (heads[u.off] - u.off) + rest.index(t), t, u.line)
        out.append(u)
    return out


def unit_word(src: str) -> str:
    return "line" if src == "code" else "sentence"


def doc_word(src: str) -> str:
    return {"code": "code", "dialogue": "meeting", "web": "text", "chat": "conversation"}[src]


def _clean(u: Unit, ctx: str, last_line: int, lo: int = 1, count: Count | None = None, hi: int | None = None) -> bool:
    """A quotable unit: no chat markup, not a '# file:' header, not on the last line, unique in the context, no banned
    phrase, no backtick / guillemet (quote styles), and ``lo``..``hi`` tokens when ``count`` is given."""
    t = u.text
    if u.line >= last_line or any(m in t for m in _MARKUP) or t.startswith("# file:"):
        return False
    if "`" in t or "«" in t or "»" in t or banned_in(t) or ctx.count(t) != 1:
        return False
    if count is not None:
        n = count(t)
        if n < lo or (hi is not None and n > hi):
            return False
    return True


_FILE = re.compile(r"^# file: (\S.*)$")
_DEF = re.compile(r"^(\s*)(?:async\s+)?def (\w+)\s*\(")
_CLASS = re.compile(r"^(\s*)class (\w+)\b")
_SPEAKER = re.compile(r"^(Speaker \d+): ?(.*)$")
_SRC_MSG = re.compile(r"<\|im_start\|>(\w+)\n(.*?)<\|im_end\|>", re.S)   # the chat UNITS' markup (parsed, never emitted)
_ROLE_HEAD = re.compile(r"(?:\A|(?<=\n\n))(User|Assistant): ")
_LABEL_LINE = re.compile(r"(?m)^\s*(?:User|Assistant):")


@dataclass
class CodeInfo:
    lines: list[str]
    offs: list[int]
    files: list[tuple[str, int, int]]          # (path, first line, end line exclusive); the last file may be cut
    file_of: list[int]                         # file index per line (-1 before the first header)
    scope: list[str | None]                    # innermost enclosing def / class name per line
    scope_kind: list[str | None]
    defs: list[tuple[int, int, str, str]]      # (line, indent, kind, name)


def code_info(ctx: str) -> CodeInfo:
    lines, offs = _lines(ctx)
    files: list[tuple[str, int, int]] = []
    file_of = [-1] * len(lines)
    scope: list[str | None] = [None] * len(lines)
    kind: list[str | None] = [None] * len(lines)
    defs = []
    stack: list[tuple[int, str, str]] = []
    for i, ln in enumerate(lines):
        m = _FILE.match(ln)
        if m:
            if files:
                files[-1] = (files[-1][0], files[-1][1], i)
            files.append((m[1].strip(), i, len(lines)))
            stack = []
        file_of[i] = len(files) - 1
        if not ln.strip():
            if stack:
                scope[i], kind[i] = stack[-1][1], stack[-1][2]
            continue
        ind = len(ln) - len(ln.lstrip())
        while stack and stack[-1][0] >= ind:
            stack.pop()
        if stack:
            scope[i], kind[i] = stack[-1][1], stack[-1][2]
        md, mc = _DEF.match(ln), _CLASS.match(ln)
        if md or mc:
            k, name = ("def", md[2]) if md else ("class", mc[2])  # type: ignore[index]
            defs.append((i, ind, k, name))
            stack.append((ind, name, k))
    return CodeInfo(lines, offs, files, file_of, scope, kind, defs)


def turns(ctx: str) -> list[tuple[int, str, str, int]]:
    """(offset of the content, speaker, content, line) of every ``Speaker N:`` line."""
    lines, offs = _lines(ctx)
    out = []
    for i, ln in enumerate(lines):
        m = _SPEAKER.match(ln)
        if m and m[2].strip():
            out.append((offs[i] + m.start(2), m[1], m[2].strip(), i))
    return out


def plain_conversation(text: str) -> str | None:
    """A chat-units conversation (Qwen3 markup: ``<|im_start|>role\ncontent<|im_end|>`` messages) as the plain
    transcript of the module docstring, or None when it cannot be rendered cleanly."""
    ms = _SRC_MSG.findall(text)
    if not ms or _SRC_MSG.sub("", text).strip():
        return None
    out = []
    for i, (role, c) in enumerate(ms):
        if role != ("user", "assistant")[i % 2]:
            return None
        if role == "assistant":
            if c.count("<think>") != c.count("</think>") or c.count("</think>") > 1:
                return None
            c = c.split("</think>", 1)[1] if "</think>" in c else c       # the reasoning block is dropped
        c = c.strip()
        if not c or _LABEL_LINE.search(c) or any(m in c for m in CHAT_MARKUP):
            return None
        out.append(CHAT_LABELS[role] + c)
    return CHAT_SEP.join(out)


def messages(ctx: str) -> list[tuple[str, str, int]]:
    """(role, content, offset of the content in ``ctx``) of every message of a plain chat transcript (a message runs
    from its ``User: `` / ``Assistant: `` label, at the start or after a blank line, to the next label's blank line)."""
    heads = list(_ROLE_HEAD.finditer(ctx))
    out = []
    for i, m in enumerate(heads):
        end = heads[i + 1].start() - len(CHAT_SEP) if i + 1 < len(heads) else len(ctx)
        out.append((m[1].lower(), ctx[m.end():end], m.end()))
    return out


def chat_messages(ctx: str) -> list[dict[str, str]]:
    """``{"role", "content"}`` of every message of a plain chat transcript (:func:`messages`): what the stored
    ``messages`` of a chat row must equal (roles and contents; the reasoning is the stored messages' own)."""
    return [{"role": r, "content": c} for r, c, _off in messages(ctx)]


def _quote(rng: random.Random, s: str, code: bool) -> str:
    styles = ["«{}»"] + ([] if '"' in s else ['"{}"']) + (["`{}`"] if code else [])
    return rng.choice(styles).format(s)


def _jacc(a: str, b: str) -> float:
    x, y = set(re.findall(r"\w+", a.lower())), set(re.findall(r"\w+", b.lower()))
    return len(x & y) / max(1, len(x | y))


def _nearest(items: Sequence[Any], key: Callable[[Any], float], u: float) -> list[Any]:
    return sorted(items, key=lambda x: (abs(key(x) - u), key(x)))


def _edit(rng: random.Random, s: str, ctx: str) -> str | None:
    """``s`` with one word (>= 4 letters) replaced by another context word of >= 4 letters, absent from ``ctx``."""
    words = [m for m in re.finditer(r"[A-Za-z]{4,}", s)]
    vocab = sorted({w for w in re.findall(r"[A-Za-z]{4,}", ctx)})
    if not words or len(vocab) < 2:
        return None
    for _ in range(30):
        m = rng.choice(words)
        w = rng.choice(vocab)
        if w.lower() == m[0].lower():
            continue
        out = s[:m.start()] + w + s[m.end():]
        if out not in ctx and not banned_in(out):
            return out
    return None


def _last_line(ctx: str) -> int:
    return ctx.count("\n")


# ---------------------------------------------------------------------------------------------------- next
def _neighbour(units: Sequence[Unit], i: int, direction: str, src: str, ctx: str) -> Unit | None:
    j = i + (1 if direction == "forward" else -1)
    if not 0 <= j < len(units):
        return None
    if src == "code" and abs(units[j].line - units[i].line) != 1:     # the immediate line must be non-empty
        return None
    return units[j]


def gen_next(rng: random.Random, ctx: str, src: str, u_pos: float, count: Count, *, absent: bool = False,
             clause: bool = False) -> Task | None:
    units, last = units_of(ctx, src), _last_line(ctx)
    direction = "forward" if rng.random() < 0.7 else "backward"
    elig = []
    for i, u in enumerate(units):
        if not _clean(u, ctx, last):
            continue
        nb = _neighbour(units, i, direction, src, ctx)
        if nb is None or not _clean(nb, ctx, last):
            continue
        elig.append((i, u, nb))
    if not elig:
        return None
    near = [x for x in _nearest(elig, lambda x: x[1].off / len(ctx), u_pos)[:24]
            if ANCHOR_TOKENS[0] <= count(x[1].text) <= ANCHOR_TOKENS[1] and count(x[2].text) <= NEIGHBOUR_MAX][:6]
    if not near:
        return None
    texts = [u.text for u in units]

    def has_look(u: Unit) -> bool:
        return any(t != u.text and _jacc(t, u.text) >= LOOKALIKE_JACCARD for t in texts)

    look = [x for x in near if has_look(x[1])]
    i, u, nb = (look or near)[0]
    unit, doc = unit_word(src), doc_word(src)
    anchor, gold = u.text, nb.text
    if absent:
        e = _edit(rng, anchor, ctx)
        if e is None:
            return None
        anchor, gold = e, ABSENT_GOLD["next"].format(unit=unit, doc=doc)
    q = rng.choice(PHRASINGS["next"][direction]).format(unit=unit, doc=doc, qa=_quote(rng, anchor, src == "code"))
    q += rng.choice(PHRASINGS["clause"]["output"]).format(unit=unit)
    if clause or absent:
        q += PHRASINGS["clause"]["absent"][0]
    return Task("next", src, q, gold, {"anchor": anchor, "direction": direction, "unit": unit, "doc": doc,
                                       "lookalike": bool(look), "anchor_offset": u.off},
                None if absent else u.off / len(ctx), absent, True, None)


def _verify_next(ctx: str, t: Task) -> list[str]:
    d = t.detail
    if t.absent:
        return [] if d["anchor"] not in ctx else ["absent anchor occurs"]
    units = units_of(ctx, t.source)
    idx = [i for i, u in enumerate(units) if u.text == d["anchor"]]
    if len(idx) != 1 or ctx.count(d["anchor"]) != 1:
        return ["anchor not a unique unit"]
    nb = _neighbour(units, idx[0], d["direction"], t.source, ctx)
    return [] if nb is not None and nb.text == t.gold else ["neighbour differs from the gold"]


# ---------------------------------------------------------------------------------------------------- span
def _code_blocks(ctx: str, ci: CodeInfo | None = None) -> list[tuple[str, str, str, int, int]]:
    """(name, path, block text, first line, end line excl.) of every def / class whose block (decorators .. last
    non-blank body line) ends before the last line and lies in one file."""
    ci = ci or code_info(ctx)
    out = []
    last = len(ci.lines) - 1
    for line, ind, _k, name in ci.defs:
        f = ci.file_of[line]
        if f < 0:
            continue
        start = line
        while start - 1 > ci.files[f][1] and ci.lines[start - 1].strip().startswith("@") and \
                len(ci.lines[start - 1]) - len(ci.lines[start - 1].lstrip()) == ind:
            start -= 1
        end = line + 1
        while end < ci.files[f][2]:
            ln = ci.lines[end]
            if ln.strip() and len(ln) - len(ln.lstrip()) <= ind:
                break
            end += 1
        while end > line + 1 and not ci.lines[end - 1].strip():
            end -= 1
        if end >= last:
            continue
        out.append((name, ci.files[f][0], "\n".join(ci.lines[start:end]), start, end))
    return out


def gen_span(rng: random.Random, ctx: str, src: str, u_pos: float, count: Count, **_: Any) -> Task | None:
    if src == "code":
        blocks = _code_blocks(ctx)
        names = Counter(b[0] for b in blocks)
        _lines_, offs = _lines(ctx)
        elig = [b for b in blocks if names[b[0]] == 1 and len(re.findall(rf"(?:def|class) {re.escape(b[0])}\b", ctx)) == 1
                and not banned_in(b[0]) and ctx.count(b[2]) == 1]
        for b in _nearest(elig, lambda b: offs[b[3]] / len(ctx), u_pos)[:12]:
            n = count(b[2])
            if SPAN_CODE_TOKENS[0] <= n <= SPAN_CODE_TOKENS[1]:
                q = rng.choice(PHRASINGS["span_code"]["question"]).format(name=b[0], path=b[1])
                return Task("span", src, q, b[2], {"name": b[0], "path": b[1], "span_tokens": n},
                            offs[b[3]] / len(ctx), False, False, None)
        return None
    paras = CG.paragraphs(ctx)
    cands = []
    for off, p in paras[:-1]:
        words = p.split()
        if len(words) < 2 * CG.SPAN_WORDS:
            continue
        start = " ".join(words[:CG.SPAN_WORDS])
        if not p.startswith(start) or '"' in start or ctx.count(start) != 1 or ctx.count(p) != 1:
            continue
        if banned_in(start) or any(m in p for m in _MARKUP):
            continue
        cands.append((off, p, start))
    for off, p, start in _nearest(cands, lambda c: c[0] / len(ctx), u_pos)[:12]:
        n = count(p)
        if CG.SPAN_TOKENS[0] <= n <= CG.SPAN_TOKENS[1]:
            q = rng.choice(CG.PHRASINGS["span"]["question"]).format(start=start)
            return Task("span", src, q, p, {"start": start, "offset": off, "span_tokens": n}, off / len(ctx),
                        False, False, None)
    return None


def _verify_span(ctx: str, t: Task) -> list[str]:
    d = t.detail
    if t.source == "code":
        got = [b[2] for b in _code_blocks(ctx) if b[0] == d["name"] and b[1] == d["path"]]
        return [] if got == [t.gold] else ["code block re-parsed differs"]
    if ctx.count(t.gold) != 1 or ctx.count(d["start"]) != 1 or not t.gold.startswith(d["start"]):
        return ["span or its start not exactly once"]
    return []


# ---------------------------------------------------------------------------------------------------- kth
def _occ(ctx: str, w: str) -> list[int]:
    return [m.start() for m in re.finditer(rf"(?<![A-Za-z0-9_]){re.escape(w)}(?![A-Za-z0-9_])", ctx)]


def _unit_at(units: Sequence[Unit], offs: Sequence[int], pos: int) -> Unit | None:
    i = bisect_right(offs, pos) - 1
    if i < 0:
        return None
    u = units[i]
    return u if u.off <= pos < u.off + len(u.text) else None


def _term_units(ctx: str, src: str, lo: int, hi: int) -> dict[str, list[Unit]]:
    """Terms (>= 4 chars, not a stop word / keyword) occurring lo..hi times, each occurrence in its own clean unit."""
    units, last = units_of(ctx, src), _last_line(ctx)
    offs = [u.off for u in units]
    pat = r"[A-Za-z_][A-Za-z0-9_]{3,}" if src == "code" else r"[A-Za-z][A-Za-z'-]{3,}[A-Za-z]"
    c = Counter(re.findall(rf"(?<![A-Za-z0-9_]){pat}(?![A-Za-z0-9_])", ctx))
    out = {}
    for w, n in c.items():
        if not lo <= n <= hi or w.lower() in _STOP or w in _CODE_SKIP or banned_in(w) or "'" in w:
            continue
        if src == "chat" and w + ": " in CHAT_LABELS.values():          # a role label is not a term
            continue
        occ = _occ(ctx, w)
        if len(occ) != n:
            continue
        us = [_unit_at(units, offs, p) for p in occ]
        if any(u is None for u in us) or len({u.off for u in us}) != n:   # type: ignore[union-attr]
            continue
        if not all(_clean(u, ctx, last) for u in us):                     # type: ignore[arg-type]
            continue
        out[w] = us
    return out  # type: ignore[return-value]


def gen_kth(rng: random.Random, ctx: str, src: str, u_pos: float, count: Count, *, absent: bool = False,
            clause: bool = False) -> Task | None:
    terms = _term_units(ctx, src, 3, 9)
    if not terms:
        return None
    unit, doc = unit_word(src), doc_word(src)
    r = rng.random()
    form = "start" if r < 0.5 else "end" if r < 0.75 else "first" if r < 0.9 else "last"
    if form == "first" and u_pos > 0.35:         # an edge form only where its occurrence can lie near u_pos
        form = "start"
    if form == "last" and u_pos < 0.65:
        form = "end"
    if absent:
        form = "start"
    tail = u_pos >= TAIL_POS                     # near the end the last occurrence is allowed (no look-alike after)
    cands = []                                   # (term, k from start (1-based), units)
    for w, us in sorted(terms.items()):
        n = len(us)
        ks = {"start": range(1, n + tail), "end": range(1, n + tail), "first": [1], "last": [n]}[form] \
            if not absent else [n]
        cands += [(w, k, us) for k in ks]
    near = [c for c in _nearest(cands, lambda c: c[2][c[1] - 1].off / len(ctx), u_pos)[:8]
            if count(c[2][c[1] - 1].text) <= GOLD_MAX]
    if not near:
        return None
    w, k, us = near[0]
    n = len(us)
    if absent:
        o = ordinal(rng, n + 1)
        q = rng.choice(PHRASINGS["kth"]["start"]).format(w=w, unit=unit, doc=doc, ord=o)
        q += PHRASINGS["clause"]["absent_kth"][0]
        return Task("kth", src, q, ABSENT_GOLD["kth"].format(ord=o, w=w, n=n, doc=doc),
                    {"term": w, "k": n + 1, "n": n, "form": "start", "unit": unit}, None, True, True, None)
    if form == "start":
        q = rng.choice(PHRASINGS["kth"]["start"]).format(w=w, unit=unit, doc=doc, ord=ordinal(rng, k))
    elif form == "end":
        q = PHRASINGS["kth"]["end"][0].format(w=w, unit=unit, doc=doc, ord=ordinal(rng, n - k + 1))
    else:
        q = PHRASINGS["kth"]["edge"][0].format(w=w, unit=unit, doc=doc, edge=form)
    if clause:
        q += PHRASINGS["clause"]["absent_kth"][0]
    g = us[k - 1]
    return Task("kth", src, q, g.text, {"term": w, "k": k, "n": n, "form": form, "unit": unit,
                                        "offsets": [u.off for u in us]},
                g.off / len(ctx), False, True, k < n)


def _verify_kth(ctx: str, t: Task) -> list[str]:
    d = t.detail
    us = _term_units(ctx, t.source, 1, 10_000).get(d["term"])
    if us is None or len(us) != d["n"]:
        return ["term count differs"]
    if t.absent:
        return [] if d["k"] == d["n"] + 1 else ["absent k is not n + 1"]
    return [] if us[d["k"] - 1].text == t.gold else ["k-th unit differs from the gold"]


# ---------------------------------------------------------------------------------------------------- turn
def gen_turn(rng: random.Random, ctx: str, src: str, u_pos: float, count: Count, **_: Any) -> Task | None:
    if src == "dialogue":
        ts = [t for t in turns(ctx) if t[3] < _last_line(ctx)]
        by: dict[str, list[int]] = {}
        for i, t in enumerate(ts):
            by.setdefault(t[1], []).append(i)
        form = "before" if rng.random() < 1 / 3 else "said"
        cands = []
        for spk, idx in by.items():
            if len(idx) < 3:
                continue
            for k, i in enumerate(idx, 1):
                if form == "before" and (i == 0 or ts[i - 1][1] == spk):
                    continue
                g = ts[i - 1] if form == "before" else ts[i]
                if banned_in(g[2]) or any(m in g[2] for m in _MARKUP):
                    continue
                cands.append((spk, k, i, g, k < len(idx)))
        if u_pos < TAIL_POS:                                      # prefer a later turn of the same speaker
            cands = [c for c in cands if c[4]] or cands
        for spk, k, i, g, after in _nearest(cands, lambda c: ts[c[2]][0] / len(ctx), u_pos)[:10]:
            if TURN_TOKENS[0] <= count(g[2]) <= TURN_TOKENS[1]:
                o = ordinal(rng, k)
                q = rng.choice(PHRASINGS["turn"][form]).format(speaker=spk, ord=o)
                gold = f"{g[1]}: {g[2]}" if form == "before" else g[2]
                return Task("turn", src, q, gold, {"speaker": spk, "k": k, "form": form, "n": len(by[spk])},
                            ts[i][0] / len(ctx), False, False, after)
        return None
    if src != "chat":
        return None
    ms = messages(ctx)
    users = [j for j, m in enumerate(ms) if m[0] == "user"]
    if len(users) < 3:
        return None
    form = "reply" if rng.random() < 0.5 else "my"
    cands = []
    for k, j in enumerate(users, 1):
        if form == "my":
            g = ms[j][1].strip()
            lo, hi = TURN_TOKENS
            off = ms[j][2] + ms[j][1].index(g) if g else 0
        else:
            if j + 1 >= len(ms) or ms[j + 1][0] != "assistant":
                continue
            g = ms[j + 1][1].strip()
            lo, hi = REPLY_TOKENS["turn"]
            off = ms[j + 1][2] + ms[j + 1][1].index(g) if g else 0      # the reproduced reply's position
        if not g or banned_in(g) or any(m in g for m in _MARKUP):
            continue
        cands.append((k, j, g, lo, hi, off))
    for k, _j, g, lo, hi, off in _nearest(cands, lambda c: c[5] / len(ctx), u_pos)[:6]:
        if lo <= count(g) <= hi:
            q = PHRASINGS["turn"][form][0].format(ord=ordinal(rng, k))
            return Task("turn", src, q, g, {"k": k, "form": form, "n": len(users)}, off / len(ctx), False,
                        False, k < len(users))
    return None


def _verify_turn(ctx: str, t: Task) -> list[str]:
    d = t.detail
    if t.source == "dialogue":
        ts = [x for x in turns(ctx) if x[3] < _last_line(ctx)]
        idx = [i for i, x in enumerate(ts) if x[1] == d["speaker"]]
        if len(idx) != d["n"]:
            return ["speaker turn count differs"]
        i = idx[d["k"] - 1]
        g = f"{ts[i - 1][1]}: {ts[i - 1][2]}" if d["form"] == "before" else ts[i][2]
        return [] if g == t.gold else ["turn differs from the gold"]
    ms = messages(ctx)
    users = [j for j, m in enumerate(ms) if m[0] == "user"]
    if len(users) != d["n"]:
        return ["user message count differs"]
    j = users[d["k"] - 1]
    if j + (d["form"] != "my") >= len(ms):
        return ["chat turn missing"]
    g = ms[j][1].strip() if d["form"] == "my" else ms[j + 1][1].strip()
    return [] if g == t.gold else ["chat turn differs from the gold"]


# ---------------------------------------------------------------------------------------------------- order
def _order_units(ctx: str, src: str, count: Count) -> list[Unit]:
    last = _last_line(ctx)
    return [u for u in units_of(ctx, src) if _clean(u, ctx, last) and '"' not in u.text]


def gen_order(rng: random.Random, ctx: str, src: str, u_pos: float, count: Count, *, absent: bool = False,
              clause: bool = False) -> Task | None:
    us = _order_units(ctx, src, count)
    if len(us) < 8:
        return None
    unit, doc = unit_word(src), doc_word(src)
    form = "pair" if rng.random() < 0.5 or absent else "sort"
    L = len(ctx)

    def pick(u: float, taken: set[int]) -> Unit | None:
        for x in _nearest(us, lambda x: x.off / L, u)[:30]:
            if x.off not in taken and 8 <= count(x.text) <= 60:
                return x
        return None

    if form == "pair":
        ua, ub = rng.random(), rng.random()
        if abs(ua - ub) < 0.05:
            ub = (ua + 0.5) % 1.0
        a = pick(ua, set())
        b = pick(ub, {a.off} if a else set())
        if a is None or b is None:
            return None
        ta, tb = a.text, b.text
        first = "A" if a.off < b.off else "B"
        j = rng.randrange(2)
        tmpl = PHRASINGS["order"]["pair"][j]
        if absent:
            miss = rng.choice("AB")
            e = _edit(rng, ta if miss == "A" else tb, ctx)
            if e is None:
                return None
            ta, tb = (e, tb) if miss == "A" else (ta, e)
            gold = ABSENT_GOLD["order"].format(missing=miss, present="B" if miss == "A" else "A", doc=doc)
        else:
            win = ta if first == "A" else tb
            gold = f"{first}: {win}" if j == 0 else win
        q = tmpl.format(doc=doc, qa=_quote(rng, ta, src == "code"), qb=_quote(rng, tb, src == "code"))
        if clause or absent:
            q += PHRASINGS["clause"]["absent"][0]
        return Task("order", src, q, gold, {"form": "pair", "a": ta, "b": tb, "template": j,
                                            "missing": (miss if absent else None)},
                    None, absent, True, None)
    m = rng.randint(4, 6)
    got: list[Unit] = []
    for s in range(m):
        x = pick((s + rng.random()) / m, {g.off for g in got})
        if x is None:
            return None
        got.append(x)
    shuf = list(got)
    while [g.off for g in shuf] == sorted(g.off for g in shuf):
        rng.shuffle(shuf)
    lst = "\n".join(f"- {g.text}" for g in shuf)
    q = rng.choice(PHRASINGS["order"]["sort"]).format(n=m, units=unit + "s", doc=doc, list=lst)
    gold = "\n".join(g.text for g in sorted(got, key=lambda g: g.off))
    return Task("order", src, q, gold, {"form": "sort", "items": [g.text for g in shuf]}, None, False, False, None)


def _verify_order(ctx: str, t: Task) -> list[str]:
    d = t.detail
    if d["form"] == "pair":
        a, b = d["a"], d["b"]
        if t.absent:
            miss = d["missing"]
            gone, there = (a, b) if miss == "A" else (b, a)
            return [] if gone not in ctx and ctx.count(there) == 1 else ["absent pair check failed"]
        if ctx.count(a) != 1 or ctx.count(b) != 1:
            return ["pair quote not unique"]
        first = "A" if ctx.index(a) < ctx.index(b) else "B"
        win = a if first == "A" else b
        g = f"{first}: {win}" if d["template"] == 0 else win
        return [] if g == t.gold else ["earlier quote differs"]
    items = d["items"]
    if any(ctx.count(x) != 1 for x in items):
        return ["sort item not unique"]
    return [] if "\n".join(sorted(items, key=ctx.index)) == t.gold else ["document order differs"]


# ---------------------------------------------------------------------------------------------------- count
_YEAR = re.compile(r"(?<![\d.,$])(1\d{3}|20\d{2})(?![\d,]|\.\d)")


def _complete_files(ci: CodeInfo) -> list[int]:
    return list(range(len(ci.files) - 1))      # the last file may be cut


def _file_text(ci: CodeInfo, f: int) -> str:
    _p, a, b = ci.files[f]
    return "\n".join(ci.lines[a + 1:b])


def _topids(ci: CodeInfo, f: int) -> list[tuple[str, int]] | None:
    c = Counter(w for w in re.findall(r"(?<![A-Za-z0-9_])[A-Za-z_][A-Za-z0-9_]{2,}(?![A-Za-z0-9_])", _file_text(ci, f))
                if w not in _CODE_SKIP)
    top = c.most_common(6)
    if len(top) < 6 or len({n for _, n in top}) != 6:
        return None
    return top[:5]


def _file_defs(ci: CodeInfo, f: int) -> list[str]:
    _p, a, b = ci.files[f]
    return [name for line, _i, k, name in ci.defs if a < line < b and k == "def"]


def _years(ctx: str) -> list[tuple[str, int]]:
    seen: dict[str, int] = {}
    for m in _YEAR.finditer(ctx):
        if 1000 <= int(m[1]) <= 2099 and m[1] not in seen:
            seen[m[1]] = m.start()
    return list(seen.items())


def _speaker_counts(ctx: str) -> list[tuple[str, int]]:
    c: dict[str, int] = {}
    for _o, spk, _t, _l in turns(ctx):
        c[spk] = c.get(spk, 0) + 1
    return list(c.items())


def gen_count(rng: random.Random, ctx: str, src: str, u_pos: float, count: Count, *, kind: str = "term",
              **_: Any) -> Task | None:
    L, unit, doc = len(ctx), unit_word(src), doc_word(src)
    if kind == "term":
        terms = _term_units(ctx, src, 2, 12)
        el = sorted((w, us) for w, us in terms.items() if sum(u.off < L / 2 for u in us) * 2 >= len(us)
                    and sum(count(u.text) for u in us) <= GOLD_MAX)
        if not el:
            return None
        w, us = rng.choice(el)
        q = PHRASINGS["count"]["term"][0].format(w=w, doc=doc, unit=unit)
        return Task("count", src, q, f"{len(us)}\n" + "\n".join(u.text for u in us), {"kind": kind, "term": w,
                                                                                      "n": len(us)})
    if kind == "speakers":
        sc = _speaker_counts(ctx)
        if not 2 <= len(sc) <= 12:
            return None
        return Task("count", src, PHRASINGS["count"]["speakers"][0], "\n".join(f"{s}: {n}" for s, n in sc),
                    {"kind": kind})
    if kind == "years":
        ys = _years(ctx)
        if not 3 <= len(ys) <= 15 or sum(o < L / 2 for _y, o in ys) * 2 < len(ys):
            return None
        return Task("count", src, PHRASINGS["count"]["years"][0], "\n".join(y for y, _o in ys), {"kind": kind})
    ci = code_info(ctx)
    files = _complete_files(ci)
    rng.shuffle(files)
    for f in files:
        path = ci.files[f][0]
        if banned_in(path):
            continue
        if kind == "topids":
            top = _topids(ci, f)
            if top is None:
                continue
            q = PHRASINGS["count"]["topids"][0].format(path=path)
            return Task("count", src, q, "\n".join(f"{w}: {n}" for w, n in top), {"kind": kind, "path": path})
        if kind == "defs":
            ds = _file_defs(ci, f)
            first_half = ci.offs[ci.files[f][1]] < L / 2
            if not 3 <= len(ds) <= 25 or not first_half:
                continue
            q = PHRASINGS["count"]["defs"][0].format(path=path)
            return Task("count", src, q, "\n".join(ds), {"kind": kind, "path": path})
    return None


def _verify_count(ctx: str, t: Task) -> list[str]:
    d, k = t.detail, t.detail["kind"]
    if k == "term":
        us = _term_units(ctx, t.source, 1, 10_000).get(d["term"])
        g = None if us is None else f"{len(us)}\n" + "\n".join(u.text for u in us)
    elif k == "speakers":
        g = "\n".join(f"{s}: {n}" for s, n in _speaker_counts(ctx))
    elif k == "years":
        g = "\n".join(y for y, _o in _years(ctx))
    else:
        ci = code_info(ctx)
        fs = [f for f in _complete_files(ci) if ci.files[f][0] == d["path"]]
        if len(fs) != 1:
            return ["file not found once"]
        if k == "topids":
            top = _topids(ci, fs[0])
            g = None if top is None else "\n".join(f"{w}: {n}" for w, n in top)
        else:
            g = "\n".join(_file_defs(ci, fs[0]))
    return [] if g == t.gold else [f"count ({k}) re-derived differs"]


# ---------------------------------------------------------------------------------------------------- xref
def _calls(ci: CodeInfo, name: str, skip: int) -> list[int]:
    pat = re.compile(rf"(?<![A-Za-z0-9_.]){re.escape(name)}\(")
    last = len(ci.lines) - 1
    return [i for i, ln in enumerate(ci.lines) if i not in (skip, last) and pat.search(ln)
            and not ln.lstrip().startswith("#")]


def _defined_once(ci: CodeInfo) -> dict[str, tuple[int, str]]:
    c = Counter(name for _l, _i, _k, name in ci.defs)
    return {name: (line, k) for line, _i, k, name in ci.defs if c[name] == 1 and len(name) >= 4
            and not name.startswith("__") and not banned_in(name)}


def _callers(ci: CodeInfo, g: str, line: int) -> list[str] | None:
    out: list[str] = []
    for i in _calls(ci, g, line):
        if ci.file_of[i] < 0 or ci.scope_kind[i] != "def" or ci.scope[i] is None:
            return None
        s = f"{ci.files[ci.file_of[i]][0]}: {ci.scope[i]}"
        if s not in out:
            out.append(s)
    return out


_IMP = re.compile(r"^\s*import ([\w.]+) as (\w+)\s*$")
_FROM = re.compile(r"^\s*from ([\w.]+) import (\w+) as (\w+)\s*$")


def _aliases(ci: CodeInfo, ctx: str) -> list[tuple[str, str, int]]:
    """(alias, target, line) of import aliases defined once in the context and used later in the same file."""
    out = []
    for i, ln in enumerate(ci.lines):
        m, f = _IMP.match(ln), _FROM.match(ln)
        if not (m or f):
            continue
        a, target = (m[2], m[1]) if m else (f[3], f"{f[1]}.{f[2]}")  # type: ignore[index]
        if len(a) < 2 or a == target.rsplit(".", 1)[-1] or banned_in(a + target):
            continue
        if len(re.findall(rf"(?<![A-Za-z0-9_])as {re.escape(a)}(?![A-Za-z0-9_])", ctx)) != 1:
            continue
        fi = ci.file_of[i]
        end = ci.files[fi][2] if fi >= 0 else len(ci.lines)
        pat = re.compile(rf"(?<![A-Za-z0-9_.]){re.escape(a)}(?![A-Za-z0-9_])")
        if any(pat.search(ci.lines[j]) for j in range(i + 1, end)):
            out.append((a, target, i))
    return out


def _whosaid_cands(ctx: str, count: Count | None = None) -> list[tuple[Unit, str, Unit]]:
    """(sentence, speaker, previous sentence) for clean non-first sentences of a meeting turn."""
    ts = {t[3]: t for t in turns(ctx)}
    units, last = sentences(ctx), _last_line(ctx)
    out = []
    for i, u in enumerate(units):
        t = ts.get(u.line)
        if t is None or i == 0 or units[i - 1].line != u.line or u.off <= t[0]:
            continue
        if not _clean(u, ctx, last) or not _clean(units[i - 1], ctx, last):
            continue
        out.append((u, t[1], units[i - 1]))
    return out


def gen_xref(rng: random.Random, ctx: str, src: str, u_pos: float, count: Count, *, kind: str = "defof",
             absent: bool = False, clause: bool = False) -> Task | None:
    if src == "dialogue":
        cands = [c for c in _whosaid_cands(ctx) if 6 <= count(c[0].text) <= 60 and count(c[2].text) <= GOLD_MAX]
        if not cands:
            return None
        u, spk, prev = _nearest(cands, lambda c: c[0].off / len(ctx), u_pos)[0]
        quote, gold = u.text, f"{spk}\n{prev.text}"
        if absent:
            e = _edit(rng, quote, ctx)
            if e is None:
                return None
            quote, gold = e, ABSENT_GOLD["whosaid"]
        q = PHRASINGS["xref"]["whosaid"][0].format(qa=_quote(rng, quote, False))
        if clause or absent:
            q += PHRASINGS["clause"]["absent"][0]
        return Task("xref", src, q, gold, {"kind": "whosaid", "quote": quote}, None if absent else u.off / len(ctx),
                    absent, True, None)
    ci = code_info(ctx)
    if len(ci.files) < 2:
        return None
    once = _defined_once(ci)
    if kind == "defof":
        cands = []
        for name, (line, _k) in sorted(once.items()):
            fy = ci.file_of[line]
            other = [i for i in _calls(ci, name, line) if ci.file_of[i] not in (fy, -1)]
            if other and line < len(ci.lines) - 1:
                cands.append((name, line, ci.files[ci.file_of[other[0]]][0]))
        if not cands:
            return None
        name, line, px = rng.choice(cands)
        j = rng.randrange(2)
        q = PHRASINGS["xref"]["defof"][j].format(f=name, path_x=px)
        return Task("xref", src, q, f"{ci.files[ci.file_of[line]][0]}\n{ci.lines[line].strip()}",
                    {"kind": kind, "name": name, "used_in": px})
    if kind == "callers":
        cands = []
        for name, (line, k) in sorted(once.items()):
            if k != "def":
                continue
            cs = _callers(ci, name, line)
            if cs and 1 <= len(cs) <= 6:
                cands.append((name, line, cs))
        if not cands:
            return None
        name, line, cs = rng.choice(cands)
        q = PHRASINGS["xref"]["callers"][0].format(g=name)
        return Task("xref", src, q, "\n".join(cs), {"kind": kind, "name": name})
    al = _aliases(ci, ctx)
    if not al:
        return None
    a, target, line = rng.choice(al)
    q = PHRASINGS["xref"]["alias"][0].format(a=a)
    return Task("xref", src, q, f"{target}\n{ci.lines[line].strip()}", {"kind": "alias", "alias": a})


def _verify_xref(ctx: str, t: Task) -> list[str]:
    d = t.detail
    if d["kind"] == "whosaid":
        if t.absent:
            return [] if d["quote"] not in ctx else ["absent quote occurs"]
        got = [f"{spk}\n{prev.text}" for u, spk, prev in _whosaid_cands(ctx) if u.text == d["quote"]]
        return [] if got == [t.gold] else ["speaker / previous sentence differ"]
    ci = code_info(ctx)
    once = _defined_once(ci)
    if d["kind"] == "defof":
        if d["name"] not in once:
            return ["name not defined once"]
        line = once[d["name"]][0]
        g = f"{ci.files[ci.file_of[line]][0]}\n{ci.lines[line].strip()}"
    elif d["kind"] == "callers":
        if d["name"] not in once:
            return ["name not defined once"]
        cs = _callers(ci, d["name"], once[d["name"]][0])
        g = None if cs is None else "\n".join(cs)
    else:
        got = [(tg, ln) for a, tg, ln in _aliases(ci, ctx) if a == d["alias"]]
        g = None if len(got) != 1 else f"{got[0][0]}\n{ci.lines[got[0][1]].strip()}"
    return [] if g == t.gold else [f"xref ({d['kind']}) re-derived differs"]


# ---------------------------------------------------------------------------------------------------- locate
def _paragraph_of(ctx: str) -> tuple[list[int], list[str]]:
    """Per line: its paragraph number (non-empty lines counted from 1; 0 for blank lines); per paragraph its first
    sentence."""
    lines, _o = _lines(ctx)
    num, firsts, n = [], [], 0
    for ln in lines:
        if ln.strip():
            n += 1
            num.append(n)
            ss = sentences(ln)
            firsts.append(ss[0].text if ss else ln.strip())
        else:
            num.append(0)
    return num, firsts


def _locate_gold(ctx: str, src: str, u: Unit, ci: CodeInfo | None = None) -> str | None:
    if src == "code":
        ci = ci or code_info(ctx)
        f = ci.file_of[u.line]
        if f < 0:
            return None
        return f"{ci.files[f][0]}: {ci.scope[u.line] or 'module level'}"
    if src == "dialogue":
        ts = turns(ctx)
        t = [x for x in ts if x[3] == u.line]
        if not t or u.off <= t[0][0]:
            return None
        spk = t[0][1]
        k = [x[3] for x in ts if x[1] == spk].index(u.line) + 1
        return f"{spk}, {ord_word(k)} turn"
    num, firsts = _paragraph_of(ctx)
    p = num[u.line]
    return f"{p}\n{firsts[p - 1]}" if p else None


def gen_locate(rng: random.Random, ctx: str, src: str, u_pos: float, count: Count, **_: Any) -> Task | None:
    units, last = units_of(ctx, src), _last_line(ctx)
    ci = code_info(ctx) if src == "code" else None
    cands = [u for u in units if _clean(u, ctx, last)]
    if src == "code":
        cands = [u for u in cands if not _DEF.match(u.text) and not _CLASS.match(u.text)]
    for u in _nearest(cands, lambda x: x.off / len(ctx), u_pos)[:40]:
        lo = 4 if src == "code" else 6
        if not lo <= count(u.text) <= 60:
            continue
        g = _locate_gold(ctx, src, u, ci)
        if g is None or banned_in(g):
            continue
        if src == "code":
            q = rng.choice(PHRASINGS["locate"]["code"]).format(line=u.text)
        else:
            q = PHRASINGS["locate"][src][0].format(qa=_quote(rng, u.text, False))
        return Task("locate", src, q, g, {"quote": u.text}, u.off / len(ctx), False, False, None)
    return None


def _verify_locate(ctx: str, t: Task) -> list[str]:
    us = [u for u in units_of(ctx, t.source) if u.text == t.detail["quote"]]
    if len(us) != 1 or ctx.count(t.detail["quote"]) != 1:
        return ["quote not a unique unit"]
    return [] if _locate_gold(ctx, t.source, us[0]) == t.gold else ["location differs"]


# ---------------------------------------------------------------------------------------------------- chatrecall
def gen_chatrecall(rng: random.Random, ctx: str, src: str, u_pos: float, count: Count, *,
                   categories: Sequence[str] = (), **_: Any) -> Task | None:
    """``categories`` = the AM category of each conversation in context order (one user request each)."""
    ms = messages(ctx)
    users = [j for j, m in enumerate(ms) if m[0] == "user"]
    if len(users) != len(categories) or src != "chat":
        return None
    by: dict[str, list[int]] = {}
    for k, c in enumerate(categories):
        by.setdefault(c, []).append(k)
    r = rng.random()
    form = "start" if r < 0.6 else "end" if r < 0.9 else "recent"
    cands = []
    for c, ks in sorted(by.items()):
        m = len(ks)
        if m < 2 or c not in CAT_PHRASE:
            continue
        for i, k in enumerate(ks, 1):
            ok = {"start": i < m or u_pos >= TAIL_POS, "end": i < m - 1 or (m == 2 and i == 1) or u_pos >= TAIL_POS,
                  "recent": i == m}[form]
            j = users[k]
            if not ok or j + 1 >= len(ms) or ms[j + 1][0] != "assistant":
                continue
            g = ms[j + 1][1].strip()
            if g and not banned_in(g) and not any(x in g for x in _MARKUP):
                cands.append((c, i, m, j, g, ms[j + 1][2] + ms[j + 1][1].index(g)))   # the reply's position
    for c, i, m, j, g, off in _nearest(cands, lambda x: x[5] / len(ctx), u_pos)[:6]:
        if not REPLY_TOKENS["chatrecall"][0] <= count(g) <= REPLY_TOKENS["chatrecall"][1]:
            continue
        if form == "start":
            q = rng.choice(PHRASINGS["chatrecall"]["question"]).format(ord=ordinal(rng, i), cat=CAT_PHRASE[c])
        elif form == "end":
            q = PHRASINGS["chatrecall"]["end"][0].format(ord=ordinal(rng, m - i + 1), cat=CAT_PHRASE[c])
        else:
            q = PHRASINGS["chatrecall"]["end"][0].format(ord="first", cat=CAT_PHRASE[c])
        return Task("chatrecall", src, q, g, {"category": c, "i": i, "m": m, "form": form,
                                               "request_index": users.index(j), "categories": list(categories),
                                               "request": ms[j][1].strip()[:200]},
                    off / len(ctx), False, False, i < m)
    return None


def _verify_chatrecall(ctx: str, t: Task) -> list[str]:
    d = t.detail
    ms = messages(ctx)
    users = [j for j, m in enumerate(ms) if m[0] == "user"]
    if len(users) != len(d["categories"]):
        return ["request count differs"]
    same = [k for k, c in enumerate(d["categories"]) if c == d["category"]]
    if len(same) != d["m"] or same[d["i"] - 1] != d["request_index"]:
        return ["category index differs"]
    j = users[d["request_index"]]
    if j + 1 >= len(ms) or not ms[j][1].strip().startswith(d["request"]) or ms[j + 1][1].strip() != t.gold:
        return ["reply differs from the gold"]
    return []


# ---------------------------------------------------------------------------------------------------- dispatch
GENERATORS: dict[str, Callable[..., Task | None]] = {
    "next": gen_next, "span": gen_span, "kth": gen_kth, "turn": gen_turn, "order": gen_order, "count": gen_count,
    "xref": gen_xref, "locate": gen_locate, "chatrecall": gen_chatrecall}
_VERIFY: dict[str, Callable[[str, Task], list[str]]] = {
    "next": _verify_next, "span": _verify_span, "kth": _verify_kth, "turn": _verify_turn, "order": _verify_order,
    "count": _verify_count, "xref": _verify_xref, "locate": _verify_locate, "chatrecall": _verify_chatrecall}
QUOTED = ("next", "kth", "order", "xref")       # subtypes with absent variants (xref: who-said rows only)


def generate(subtype: str, rng: random.Random, ctx: str, src: str, u_pos: float, count: Count,
             **opts: Any) -> Task | None:
    """One task of ``subtype`` on the final context ``ctx`` of source ``src``, or None."""
    t = GENERATORS[subtype](rng, ctx, src, u_pos, count, **opts)
    if t is None or banned_in(t.question) or not t.gold.strip():
        return None
    if count(t.gold) > GOLD_MAX + 100:
        return None
    return t


def verify(ctx: str, t: Task) -> list[str]:
    """Problems (empty = ok): the gold re-derived from ``ctx`` and the task's detail."""
    bad = _VERIFY[t.subtype](ctx, t)
    if banned_in(t.question):
        bad.append(f"banned phrase in the question: {banned_in(t.question)}")
    return bad
