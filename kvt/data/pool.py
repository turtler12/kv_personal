"""Stage-1 generic pools, one build per tokenizer: ``python -m kvt.data.pool build <pin> --rule <rule>``.

The build rule lives in ONE place, ``configs/pools/generic-mix-v1.toml`` (:class:`PoolRule`; docs/DATA.md "Stage 1
docs" explains it): which units, how they are packed into docs, the file order and ids, and which tokenizer counts
each build (``builds``: pool pin -> model). This module only applies it:

* **Units** = the candidate-units pin (``rule.units``, ``units.jsonl``, made once by :func:`pin_units`): every
  candidate unit (a code file, a MeetingBank meeting, a FineWeb-long doc, a puzzle row, an AM-Qwen3 chat) of the POOL
  side of the generic-v1 split, after the original builder's filters and decontamination, in its fixed candidate
  order, per source key. Tokenizer-free: the same units feed every build. Its provenance names the pinned HF sources,
  the side split, the order, the filters and the decontamination.
* **Pack** (:func:`pack`, :func:`family_docs`) and **order + ids** (:func:`pool_rows`, :func:`grind_id`) as the rule
  file says. Only the token counts, and so the cut points (doc texts and ids), differ between tokenizers.

The self-study side of the split (``generic-selfstudy-v1``, stage 2) is a separate pin; nothing here builds it.

**Multichat** (``[multichat]`` in the rule file, ``configs/pools/generic-mix-v3.toml``; :func:`multichat_units`): the
``multichat`` family's units are whole real conversations of the units pin ``multichat.units``
(``kvt.data.multichat``), each rendered as the BUILD model's own multi-turn chat (``kvt.models.chat.unit_text``),
those reaching ``doc_tokens`` taken LONGEST first (by the build's token count; ties: uid), so every doc is ONE
conversation (never packed with another); the packing rule (``max_chars`` cut) is the pool's as for every family.

**Natural mode** (``mode = "natural"`` in the rule file, e.g. ``configs/pools/longdoc-v1.toml``; :func:`natural_docs`):
one unit = one natural document (a whole repo, a book, a bound volume), never packed and never capped by chars. A
unit is eligible when its head reaches ``doc_tokens`` tokens of the build's tokenizer (its natural length is at least
that); the doc is that head, cut at a whitespace boundary (:func:`head_cut`). A family that has fewer eligible units
than ``docs_per_family`` is reported as a shortfall (not raised), and the rows interleave the families in proportion
to the docs each has (:func:`proportional_order`; equal counts = the packed mode's ``families[i % n]``). ``doc_tokens
= "L1"`` resolves per build to min(context_max of source, receiver) of the pair the build serves
(:func:`resolve_doc_tokens`). The packed mode (every existing pool) is untouched.
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from kvt import paths
from kvt.data.sources import read_pin, selection_key
from kvt.store.atomic import read_bytes, read_json, sha256_bytes, write_bytes_atomic, write_json_atomic

if TYPE_CHECKING:
    from kvt.models.chat import ChatFormat

__all__ = ["PoolRule", "Unit", "build", "encode_rows", "head_cut", "load_rule", "natural_docs", "pack", "pin_units",
           "pool_rows", "proportional_order", "resolve_doc_tokens"]

Count = Callable[[str], int]
Cut = Callable[[str, int], "tuple[str, int] | None"]
"""``cut(text, n)`` -> (the head of ``text`` reaching ``n`` tokens, its token count), or None when the whole text has
fewer than ``n`` (:func:`head_cut`)."""
MODES = ("packed", "natural")
L1_RULE = "L1"
"""``doc_tokens = "L1"``: min(context_max of source, receiver) of the pair a build serves
(:func:`resolve_doc_tokens`)."""


@dataclass(frozen=True)
class PoolRule:
    """``configs/pools/<name>.toml`` (field meanings: that file) + the globals selection namespace."""

    units: str
    families: tuple[str, ...]
    sources: Mapping[str, tuple[str, ...]]
    docs_per_family: int
    doc_tokens: int
    joiner: str
    max_chars: int
    selection: Mapping[str, str]          # namespace, dataset_name, split
    builds: Mapping[str, str]             # pool pin -> model name
    retrieval: Mapping[str, Any] | None = None   # the synthetic 'retrieval' family (generic-mix-v1-retr.toml)
    chat_render: str | None = None        # "receiver": chat units re-rendered in the build model's chat format (None:
    #                                       the stored text, Qwen3 markup: every v1 rule)
    build_units: Mapping[str, str] = field(default_factory=dict)   # pool pin -> its own units pin ({model, units})
    mode: str = "packed"                  # "packed" (consecutive units joined) | "natural" (one unit = one doc)
    sides: tuple[str, ...] | None = None  # natural: only units whose ``side`` is listed (None: every unit)
    doc_tokens_rule: str | None = None    # natural: "L1" = doc_tokens resolved per build (resolve_doc_tokens)
    multichat: Mapping[str, str] | None = None   # the 'multichat' family: {units: <pin>, order: "longest"} (module doc)

    @property
    def natural(self) -> bool:
        return self.mode == "natural"

    def units_for(self, pin: str) -> str:
        """The units pin a build reads (its ``[builds]`` table's ``units``, else the rule's ``units``)."""
        return self.build_units.get(pin, self.units)

    def key(self, row: int, example_id: str, text: str, text_sha256: str | None = None) -> str:
        """The selection key; ``text_sha256`` = sha256 hex of ``text.strip()`` when known (:func:`grind_id`)."""
        return selection_key(row=row, example_id=example_id, text=text.strip(), text_sha256=text_sha256,
                             **self.selection)

    def provenance(self) -> dict[str, Any]:
        if self.natural:
            return {"selection": dict(self.selection), "mode": self.mode, "doc_tokens": self.doc_tokens,
                    "doc_tokens_rule": self.doc_tokens_rule, "families": list(self.families),
                    "docs_per_family": self.docs_per_family, "sides": None if self.sides is None else list(self.sides),
                    "sources": {k: list(v) for k, v in self.sources.items()},
                    "eligibility": "one unit = one natural document; eligible when its head reaches doc_tokens tokens "
                                   "of the build's tokenizer (add_special_tokens=False); never packed, no char cap",
                    "cut": "the doc = the unit's head: through the whitespace-delimited word holding the doc_tokens-th "
                           "token of the head's tokenization, extended word by word until it counts >= doc_tokens",
                    "quotas": "per family the first docs_per_family eligible units in unit order (several sources: "
                              "rotating); a family short of them is a shortfall (reported, not raised)",
                    "interleave": "slot i = the family whose share of the docs most exceeds its rows so far (largest "
                                  "deficit, ties in family order; equal counts = families[i % n]); its id nonce puts "
                                  "its selection key in the i-th of n equal key ranges"}
        return {"selection": dict(self.selection), "doc_tokens": self.doc_tokens, "joiner": self.joiner,
                "max_chars": self.max_chars, "families": list(self.families), "docs_per_family": self.docs_per_family,
                "sources": {k: list(v) for k, v in self.sources.items()},
                "interleave": "row i = family families[i % n_families]; its id nonce puts its selection key in the "
                              "i-th of n equal key ranges",
                **({} if self.retrieval is None else {"retrieval": dict(self.retrieval)}),
                **({} if self.chat_render is None else {"chat_render": CHAT_RENDER_RULE}),
                **({} if self.multichat is None else {"multichat": {**self.multichat, "rule": MULTICHAT_RULE}})}


CHAT_RENDER_RULE = ("chat units (one exchange each, stored in the chat format configs/data_tokenizers.toml "
                    "[chat_units] names for the units pin) parsed back into messages (kvt.data.chatunits.parse_stored, "
                    "lossless) and rendered in the BUILD model's own chat format "
                    "(kvt.models.chat.unit_text: the thinking-off opener + the user turn + the assistant turn with its "
                    "reasoning block as the template shows it, no generation prompt, start tokens removed); a unit "
                    "whose message text encodes to special tokens of the build's tokenizer is dropped (counted)")


MULTICHAT_RULE = ("the multichat family: every conversation of the units pin (kvt.data.multichat) rendered as the BUILD "
                  "model's whole multi-turn chat (kvt.models.chat.unit_text: thinking-off opener + every turn, no "
                  "generation prompt, start tokens removed; a conversation whose text encodes to special tokens of "
                  "the build's tokenizer is dropped, counted); those reaching doc_tokens tokens in LONGEST-first order "
                  "(the build's token count of the whole rendered chat; ties: uid); one conversation per doc, then "
                  "the pool's max_chars cut")
MULTICHAT_FAMILY = "multichat"


def _builds(name: str, raw: Mapping[str, Any]) -> tuple[dict[str, str], dict[str, str]]:
    """(pool pin -> model, pool pin -> its own units pin) of a ``[builds]`` table: values are a model name or a table
    ``{model, units}``."""
    models, units = {}, {}
    for pin, v in raw.items():
        if isinstance(v, Mapping):
            if set(v) - {"model", "units"} or not isinstance(v.get("model"), str):
                raise ValueError(f"pools/{name}.toml: [builds] {pin!r} must be a model name or {{model, units}}")
            models[pin] = str(v["model"])
            if "units" in v:
                units[pin] = str(v["units"])
        else:
            models[pin] = str(v)
    return models, units


def load_rule(name: str = "generic-mix-v1", *, root: Path | None = None) -> PoolRule:
    """The pool rule ``<root or configs>/pools/<name>.toml`` (namespace: globals ``docs.namespace``)."""
    from kvt.config.load import load_globals, read_toml

    d = read_toml((root or paths.configs_dir()) / "pools" / f"{name}.toml")
    builds, build_units = _builds(name, d["builds"])  # type: ignore[arg-type]
    chat_render = d.get("chat_render")
    if chat_render not in (None, "receiver"):
        raise ValueError(f"pools/{name}.toml: chat_render must be \"receiver\" (or absent), got {chat_render!r}")
    sel = dict(d["selection"])  # type: ignore[call-overload]
    if set(sel) != {"dataset_name", "split"}:
        raise ValueError(f"pools/{name}.toml: selection must be {{dataset_name, split}}")
    fams = tuple(d["families"])  # type: ignore[arg-type]
    srcs = {str(k): tuple(v) for k, v in d["sources"].items()}  # type: ignore[union-attr]
    if set(srcs) != set(fams):
        raise ValueError(f"pools/{name}.toml: sources must name every family exactly")
    mode = str(d.get("mode", "packed"))
    if mode not in MODES:
        raise ValueError(f"pools/{name}.toml: mode must be one of {MODES}, got {mode!r}")
    if mode == "natural":
        bad = sorted({"joiner", "max_chars", "retrieval", "chat_render"} & set(d))
        if bad:
            raise ValueError(f"pools/{name}.toml: a natural-mode pool has no {bad} (one unit = one doc, never packed "
                             "or char-capped)")
        dt = d["doc_tokens"]
        if not (dt == L1_RULE or (type(dt) is int and dt >= 1)):
            raise ValueError(f"pools/{name}.toml: doc_tokens must be a positive int or {L1_RULE!r}, got {dt!r}")
        sides = d.get("sides")
        return PoolRule(units=str(d["units"]), families=fams, sources=srcs, docs_per_family=int(d["docs_per_family"]),
                        doc_tokens=dt if isinstance(dt, int) else 0, joiner="", max_chars=0,
                        selection={"namespace": load_globals(root=root).docs.namespace, **sel},
                        builds=builds, build_units=build_units,
                        mode=mode, sides=None if sides is None else tuple(str(s) for s in sides),  # type: ignore
                        doc_tokens_rule=dt if isinstance(dt, str) else None)
    mc = d.get("multichat")
    if mc is not None:
        if (not isinstance(mc, Mapping) or set(mc) != {"units", "order"} or mc.get("order") != "longest"
                or MULTICHAT_FAMILY not in fams or srcs[MULTICHAT_FAMILY] != (MULTICHAT_FAMILY,)):
            raise ValueError(f"pools/{name}.toml: [multichat] must be {{units, order = \"longest\"}} with a family "
                             f"{MULTICHAT_FAMILY!r} whose sources are [{MULTICHAT_FAMILY!r}]")
    elif MULTICHAT_FAMILY in fams:
        raise ValueError(f"pools/{name}.toml: family {MULTICHAT_FAMILY!r} needs a [multichat] table")
    return PoolRule(units=str(d["units"]), families=fams, sources=srcs, docs_per_family=int(d["docs_per_family"]),
                    doc_tokens=int(d["doc_tokens"]), joiner=str(d["joiner"]), max_chars=int(d["max_chars"]),
                    selection={"namespace": load_globals(root=root).docs.namespace, **sel},
                    builds=builds, build_units=build_units,
                    retrieval=dict(d["retrieval"]) if "retrieval" in d else None,  # type: ignore[call-overload]
                    chat_render=None if chat_render is None else str(chat_render),
                    multichat=None if mc is None else {k: str(v) for k, v in mc.items()})  # type: ignore[union-attr]


def load_rules(*, root: Path | None = None) -> dict[str, PoolRule]:
    """Every pool rule ``configs/pools/*.toml`` by name."""
    d = (root or paths.configs_dir()) / "pools"
    return {p.stem: load_rule(p.stem, root=root) for p in sorted(d.glob("*.toml"))}


@dataclass(frozen=True)
class Unit:
    """One candidate unit of the units pin."""

    key: str          # source key (web, code, dialogue, openthoughts, kk, fld, chat)
    uid: str          # "<source>:<native id>"
    source: str       # the doc's source label (github-code-clean, meetingbank, fineweb, ...)
    text: str
    license: str | None = None
    side: str | None = None   # the units pin's split side, when it records one (natural mode: ``PoolRule.sides``)


# ------------------------------------------------------------------------------------------------- packing
def truncate(text: str, max_chars: int) -> str:
    """``text`` cut at the last space before ``max_chars`` (or at ``max_chars`` when that space is in the first half)."""
    if len(text) <= max_chars:
        return text
    cut = text.rfind(" ", 0, max_chars)
    return text[: cut if cut > max_chars // 2 else max_chars]


def pack(units: Sequence[Unit], count: Count, n_docs: int, rule: PoolRule) -> list[dict[str, Any]]:
    """Up to ``n_docs`` docs of consecutive ``units`` (the rule file); ``count`` = the tokenizer's count of a text."""
    target = rule.doc_tokens
    docs: list[dict[str, Any]] = []
    i = 0
    memo: dict[str, int] = {}
    while len(docs) < n_docs and i < len(units):
        parts: list[Unit] = []
        est = 0
        while i < len(units):
            u = units[i]
            parts.append(u)
            if u.uid not in memo:
                memo[u.uid] = count(u.text.strip())
            est += memo[u.uid]
            i += 1
            if est >= target:
                text = rule.joiner.join(p.text for p in parts).strip()
                n = count(text)
                if n >= target:
                    break
        else:
            text = rule.joiner.join(p.text for p in parts).strip()
            n = count(text)
            if n < target:
                break
        if len(text) > rule.max_chars:
            cut = truncate(text, rule.max_chars).strip()
            m = count(cut)
            if m >= target:
                text, n = cut, m
        docs.append({"text": text, "n_tokens": n, "parts": [p.uid for p in parts], "source": parts[0].source})
    return docs


PREFETCH_CHARS_PER_TOKEN = 8
"""Fast builds: :func:`prefetch_counts` tokenizes each source's units up to ``docs_per_family x doc_tokens x 8``
chars, in parallel: the packing reads about ``docs_per_family x doc_tokens x (chars per token)`` chars, and the pinned
sources run 3-5 chars per token, so it finds every count it needs (a source sparser than 8 is counted as it goes)."""


def prefetch_counts(units: Mapping[str, Sequence[Unit]], rule: PoolRule, count: Count, jobs: int | None
                    ) -> dict[str, int]:
    """``{stripped unit text: count}`` of the units the packing will read (each packed source's head, by
    :data:`PREFETCH_CHARS_PER_TOKEN`), counted in ``jobs`` forked workers; a speed-up only (a unit past the head is
    counted when the packing reaches it)."""
    from kvt.data.fastbuild import pmap

    texts: list[str] = []
    for fam in rule.families:
        if fam in (RETR_FAMILY, MULTICHAT_FAMILY):
            continue
        for s in rule.sources[fam]:
            chars = 0
            for u in units.get(s, ()):
                if chars >= rule.docs_per_family * rule.doc_tokens * PREFETCH_CHARS_PER_TOKEN:
                    break
                texts.append(u.text.strip())
                chars += len(texts[-1])
    return dict(zip(texts, pmap(count, texts, jobs, min_per_job=16), strict=True))


def family_docs(units: Mapping[str, Sequence[Unit]], count: Count, rule: PoolRule, *, jobs: int | None = 1
                ) -> dict[str, list[dict[str, Any]]]:
    """``rule.docs_per_family`` docs of every family (several sources: rotating); raises when a family falls short.
    The sources are packed independently, in ``jobs`` forked workers (the docs do not depend on ``jobs``)."""
    from kvt.data.fastbuild import pmap

    srcs = [s for fam in rule.families if not (rule.retrieval is not None and fam == RETR_FAMILY)
            for s in rule.sources[fam]]
    packed = dict(zip(srcs, pmap(lambda s: pack(units.get(s, ()), count, rule.docs_per_family, rule), srcs, jobs,
                                 min_per_job=1), strict=True))
    out = {}
    for fam in rule.families:
        if rule.retrieval is not None and fam == RETR_FAMILY:
            out[fam] = [d | {"family": fam} for d in retrieval_docs(units.get(RETR_FAMILY, ()), count, rule)]
            continue
        per_src = {s: packed[s] for s in rule.sources[fam]}
        docs: list[dict[str, Any]] = []
        for s in itertools.cycle(rule.sources[fam]):
            if len(docs) == rule.docs_per_family or not any(per_src.values()):
                break
            if per_src[s]:
                docs.append(per_src[s].pop(0))
        if len(docs) < rule.docs_per_family:
            raise RuntimeError(f"pool: only {len(docs)} {fam} docs reach {rule.doc_tokens} tokens "
                               f"({rule.docs_per_family} needed)")
        out[fam] = [d | {"family": fam} for d in docs]
    return out


# ------------------------------------------------------------------------------------------------- natural documents
Offsets = Callable[[str], "Sequence[tuple[int, int]]"]
"""``offsets(text)`` -> the (start, end) char span of every token of ``text`` (add_special_tokens=False)."""
_SPACE = re.compile(r"\s")


def head_cut(text: str, n: int, count: Count, offsets: Offsets, *, probe: int = 8) -> tuple[str, int] | None:
    """The head of ``text`` (stripped) reaching ``n`` tokens, with its count, or None when the whole text has fewer.
    Rule: tokenize a head of ``probe * n`` chars (doubled until it holds more than ``n`` tokens or is the whole text);
    cut at the first whitespace at or after the end of token ``n - 1``; while the cut text counts fewer than ``n``
    tokens (a word re-tokenized at the edge), extend it to the next whitespace. The natural length is never counted
    beyond the probe: a doc is eligible exactly when such a head exists."""
    text = text.strip()
    size = max(1, probe * n)
    while True:
        head = text[:size]
        offs = offsets(head)
        if len(offs) > n or size >= len(text):
            break
        size *= 2
    if len(offs) < n:
        return None
    at = int(offs[n - 1][1])
    while True:
        m = _SPACE.search(text, at)
        cut = len(text) if m is None else m.start()
        piece = text[:cut].rstrip()
        k = count(piece)
        if k >= n:
            return piece, k
        if cut >= len(text):
            return None
        at = cut + 1


def offsets_of(tok: Any) -> Offsets:
    """:data:`Offsets` of a fast HF tokenizer (``return_offsets_mapping``; add_special_tokens=False)."""
    if not getattr(tok, "is_fast", False):
        raise ValueError("a natural-mode pool build needs a fast tokenizer (token offsets)")

    def offsets(text: str) -> list[tuple[int, int]]:
        enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
        return [(int(a), int(b)) for a, b in enc["offset_mapping"]]

    return offsets


def natural_docs(units: Mapping[str, Sequence[Unit]], cut: Cut, rule: PoolRule
                 ) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, int]]]:
    """(per family up to ``rule.docs_per_family`` docs, per family the scan counts) of the natural mode: per family
    the first eligible units in unit order (several sources: rotating, a source that runs dry is skipped), each doc =
    ``cut(unit text, doc_tokens)``. Counts: ``wanted``, ``found``, ``scanned`` (units cut), ``candidates`` (units of
    the family's sources on the rule's sides). Shortfalls are in the counts (``found < wanted``), never raised."""
    if rule.doc_tokens < 1:
        raise ValueError(f"natural pool: doc_tokens {rule.doc_tokens} unresolved (resolve_doc_tokens)")
    docs: dict[str, list[dict[str, Any]]] = {}
    scan: dict[str, dict[str, int]] = {}
    for fam in rule.families:
        per_src = {s: [u for u in units.get(s, ()) if rule.sides is None or u.side in rule.sides]
                   for s in rule.sources[fam]}
        if rule.sides is not None:
            unsided = [s for s in rule.sources[fam] for u in units.get(s, ()) if u.side is None][:1]
            if unsided:
                raise ValueError(f"natural pool: rule sides {list(rule.sides)} but source {unsided[0]!r} has units "
                                 "without a side")
        its = {s: iter(us) for s, us in per_src.items()}
        out: list[dict[str, Any]] = []
        scanned = 0
        live = list(rule.sources[fam])
        while live and len(out) < rule.docs_per_family:
            for s in list(live):
                if len(out) == rule.docs_per_family:
                    break
                for u in its[s]:
                    scanned += 1
                    got = cut(u.text, rule.doc_tokens)
                    if got is not None:
                        out.append({"text": got[0], "n_tokens": got[1], "parts": [u.uid], "source": u.source,
                                    "natural_chars": len(u.text.strip()), "family": fam})
                        break
                else:
                    live.remove(s)
        docs[fam] = out
        scan[fam] = {"wanted": rule.docs_per_family, "found": len(out), "scanned": scanned,
                     "candidates": sum(len(v) for v in per_src.values())}
    return docs, scan


def proportional_order(counts: Mapping[str, int], families: Sequence[str]) -> list[str]:
    """The family of every slot of ``sum(counts)`` rows: slot i = the family with the largest deficit ``(i + 1) *
    counts[f] / total - rows of f so far`` (ties: ``families`` order), so every prefix holds the families in about
    their share of the docs; equal counts give ``families[i % n]``."""
    total = sum(counts.get(f, 0) for f in families)
    placed = Counter[str]()
    out = []
    for i in range(total):
        f = max((f for f in families if placed[f] < counts.get(f, 0)),
                key=lambda f: ((i + 1) * counts[f] - total * placed[f], -families.index(f)))
        placed[f] += 1
        out.append(f)
    return out


def resolve_doc_tokens(rule: PoolRule, pin: str, *, root: Path | None = None) -> tuple[PoolRule, list[str]]:
    """``rule`` with ``doc_tokens = "L1"`` resolved for build ``pin`` (else unchanged): L1 = min(context_max of source,
    receiver) over the pairs the build serves = every ``configs/pairs`` pair whose receiver is the build's model and
    whose source shares the receiver's tokenizer (id and revision: the build's counts are the pair's own). Refused when
    no pair, or pairs with different L1, match. Returns (rule, the pairs)."""
    from dataclasses import replace

    from kvt.config.load import load_model, read_toml

    if rule.doc_tokens_rule is None:
        return rule, []
    if rule.doc_tokens_rule != L1_RULE:
        raise ValueError(f"unknown doc_tokens rule {rule.doc_tokens_rule!r}")
    model = load_model(rule.builds[pin], root=root)
    got: dict[str, int] = {}
    for f in sorted(((root or paths.configs_dir()) / "pairs").glob("*.toml")):
        d = read_toml(f)
        if d.get("receiver") != model.name:
            continue
        src = load_model(str(d["source"]), root=root)
        if (src.tokenizer_id, src.tokenizer_revision) == (model.tokenizer_id, model.tokenizer_revision):
            got[f.stem] = min(src.context_max, model.context_max)
    if len(set(got.values())) != 1:
        raise ValueError(f"pool build {pin!r}: doc_tokens = {L1_RULE!r} needs the pairs with receiver {model.name} and "
                         f"its tokenizer to agree on one L1, got {got or 'no pair'}")
    return replace(rule, doc_tokens=next(iter(got.values()))), sorted(got)


RETR_FAMILY = "retrieval"
HAYSTACK_FAMILIES = ("web", RETR_FAMILY, "copy", "chain")   # prompt-set families whose row unit is a FineWeb-long doc


def retrieval_docs(haystacks: Sequence[Unit], count: Count, rule: PoolRule) -> list[dict[str, Any]]:
    """``rule.docs_per_family`` synthetic retrieval docs (``[retrieval]`` table of the rule; kvt/data/retrieval_gen.py):
    doc j = ONE haystack (the first unused of ``haystacks``, given in salted order, whose head reaches the need) with
    the records of fact groups of every subtype inserted densely -- one record per D tokens, D = U[density] drawn per
    doc -- the haystack head sized so the whole doc reaches ``doc_tokens`` (+ ``margin``) tokens of ``count``. Each doc
    dict carries ``facts`` (the records, offsets, groups; the sidecar)."""
    import hashlib
    import random

    from kvt.data import retrieval_gen as RG

    r = rule.retrieval
    assert r is not None
    lo, hi = (int(x) for x in r["density_tokens_per_record"])
    target, margin = rule.doc_tokens, int(r["margin"])

    docs: list[dict[str, Any]] = []
    used: set[str] = set()
    it = iter(haystacks)
    for j in range(rule.docs_per_family):
        rng = random.Random(int(hashlib.sha256("\0".join((r["salt"], "pool", str(j))).encode()).hexdigest(), 16))
        dens = rng.randrange(lo, hi + 1)
        recs, fracs, groups = RG.dense_records(rng, max(1, target // dens))
        rec_tok = count("\n".join(recs)) + 2 * len(recs)
        need = target + margin - rec_tok
        text = ""
        for u in it:   # the first unused haystack whose head covers the need (+ 1,024 tokens of headroom)
            if u.uid in used:
                continue
            head = u.text[: 8 * (need + 2048)]
            if count(head) < need + 1024:
                continue
            n_hay = need
            for _ in range(20):
                hay = _head_tokens(head, n_hay, count)
                text, offs = RG.insert_records(hay, recs, fracs)
                text = text.strip()
                n = count(text)
                if n >= target:
                    break
                n_hay += target - n + 16
            if n >= target:
                used.add(u.uid)
                break
        else:
            raise RuntimeError(f"pool retrieval doc {j}: no haystack reaches {target} tokens with its records")
        if any(text.count(x) != 1 for x in recs):
            raise AssertionError(f"pool retrieval doc {j}: a record is missing or repeated")
        docs.append({"text": text, "n_tokens": n, "parts": [u.uid], "source": "fineweb+synthetic",
                     "facts": {"haystack": u.uid, "density_tokens_per_record": dens, "records": len(recs),
                               "groups": groups, "offsets": [text.index(x) for x in recs]}})
    return docs


def _head_tokens(text: str, n: int, count: Count) -> str:
    """The longest prefix of ``text`` ending at a line end (else a sentence end) whose count is <= ``n`` -- found by
    bisection on characters (``count`` is the only tokenizer access here)."""
    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count(text[:mid]) <= n:
            lo = mid
        else:
            hi = mid - 1
    cut = text[:lo]
    for sep in ("\n", ". "):
        k = cut.rfind(sep)
        if k >= len(cut) // 2:
            return cut[: k + len(sep)].rstrip()
    return cut


def grind_id(base: str, slot: int, n_slots: int, text: str, rule: PoolRule) -> str:
    """``base~<nonce>``, the first nonce whose selection key lies in the ``slot``-th of ``n_slots`` key ranges."""
    import hashlib

    lo, hi = slot * (1 << 256) // n_slots, (slot + 1) * (1 << 256) // n_slots
    digest = hashlib.sha256(text.strip().encode("utf-8")).hexdigest()      # once, not once per nonce
    for nonce in itertools.count():
        rid = f"{base}~{nonce}"
        if lo <= int(rule.key(slot, rid, text, digest), 16) < hi:
            return rid
    raise AssertionError


def pool_rows(units: Mapping[str, Sequence[Unit]], count: Count, rule: PoolRule, *, jobs: int | None = 1
              ) -> list[dict[str, Any]]:
    """The pool rows in file order (``row``, ``id``, ``family``, ``source``, ``n_tokens``, ``parts``, ``text``);
    ``jobs`` = :func:`family_docs`'s workers."""
    if rule.natural:
        raise ValueError("a natural-mode rule builds its rows with natural_rows")
    fam = family_docs(units, count, rule, jobs=jobs)
    n = rule.docs_per_family * len(rule.families)
    pos: Counter[str] = Counter()
    rows = []
    for slot in range(n):
        f = rule.families[slot % len(rule.families)]
        d = fam[f][pos[f]]
        rows.append({"row": slot, "id": grind_id(f"{f}-{pos[f]:02d}", slot, n, d["text"], rule), "family": f,
                     "source": d["source"], "n_tokens": d["n_tokens"], "parts": d["parts"], "text": d["text"],
                     **({"facts": d["facts"]} if "facts" in d else {})})
        pos[f] += 1
    keys = [rule.key(r["row"], r["id"], r["text"]) for r in rows]
    if keys != sorted(keys):
        raise AssertionError("pool: selection keys are not in file order")
    return rows


def natural_rows(units: Mapping[str, Sequence[Unit]], cut: Cut, rule: PoolRule
                 ) -> tuple[list[dict[str, Any]], dict[str, dict[str, int]]]:
    """(the natural-mode pool rows in file order, the per-family scan counts of :func:`natural_docs`): rows as
    :func:`pool_rows` plus ``natural_chars`` (the whole unit's stripped length), slots in
    :func:`proportional_order`. Raises only when no family has a doc."""
    fam, scan = natural_docs(units, cut, rule)
    order = proportional_order({f: len(v) for f, v in fam.items()}, rule.families)
    if not order:
        raise RuntimeError(f"natural pool: no unit of any family reaches {rule.doc_tokens} tokens ({scan})")
    pos: Counter[str] = Counter()
    rows = []
    for slot, f in enumerate(order):
        d = fam[f][pos[f]]
        rows.append({"row": slot, "id": grind_id(f"{f}-{pos[f]:02d}", slot, len(order), d["text"], rule), "family": f,
                     "source": d["source"], "n_tokens": d["n_tokens"], "natural_chars": d["natural_chars"],
                     "parts": d["parts"], "text": d["text"]})
        pos[f] += 1
    keys = [rule.key(r["row"], r["id"], r["text"]) for r in rows]
    if keys != sorted(keys):
        raise AssertionError("pool: selection keys are not in file order")
    return rows, scan


def encode_rows(rows: Sequence[Mapping[str, Any]]) -> bytes:
    """JSONL bytes of the rows (the original generic-mix-v1 serialisation)."""
    return "".join(json.dumps(dict(r), ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


# ------------------------------------------------------------------------------------------------- pins
def read_units(pin: str) -> tuple[str, dict[str, list[Unit]]]:
    """(units file sha256, units per source key in their fixed order)."""
    man, sha, rows = read_pin(pin)
    out: dict[str, list[Unit]] = {}
    for r in rows:
        if "key" in r:                                   # every packed-mode units pin: as before
            key, lic = r["key"], r.get("license")
        else:                                            # longdoc-units-v1 rows name their family, no source key
            key, lic = r["family"], _longdoc_license(r, man)
        out.setdefault(key, []).append(Unit(key=key, uid=r["uid"], source=r["source"], text=r["text"], license=lic,
                                            side=r.get("side")))
    return sha, out


def _longdoc_license(row: Mapping[str, Any], man: Mapping[str, Any]) -> str | None:
    """The licence of a longdoc-units-v1 row as the pin really records it: code rows carry ``meta.licenses`` (the
    sorted licences of the repo's kept files; joined by ``+``), books / dialogue rows none -- then the family's
    dataset-level ``license`` in the units manifest (``provenance.sources.<family>.license``: Hansard cc-by-4.0), else
    None (PG19: the emozilla mirror states none; its ``mirror_of`` is in the units pin's provenance)."""
    meta = row.get("meta") or {}
    if row.get("license") is not None or meta.get("license") is not None:
        return str(row.get("license") or meta.get("license"))
    if meta.get("licenses"):
        return "+".join(sorted(str(x) for x in meta["licenses"]))
    src = ((man.get("provenance") or {}).get("sources") or {}).get(row.get("family")) or {}
    return str(src["license"]) if src.get("license") else None


def _write_pin(pin: str, file: str, payload: bytes, provenance: Mapping[str, Any], source: str,
               extra: Mapping[str, bytes] | None = None) -> Path:
    base = paths.hot(paths.data_rel(pin))
    write_bytes_atomic(base / file, payload)
    for name, data in (extra or {}).items():
        write_bytes_atomic(base / name, data)
    write_json_atomic(base / "MANIFEST.json", {
        "pin": pin, "files": [{"path": file, "size": len(payload), "sha256": sha256_bytes(payload)}]
        + [{"path": k, "size": len(v), "sha256": sha256_bytes(v)} for k, v in (extra or {}).items()],
        "source": source, "provenance": dict(provenance)})
    return base


def pin_units(export_dir: Path, rule: PoolRule) -> Path:
    """Pin the original builder's exported pool-side units (``units.jsonl`` + ``export.json`` written by
    ``scratchpads/cleanup/pool/old_units_export.py``) as ``data/<rule.units>/`` on hot disk."""
    payload = bytes(read_bytes(export_dir / "units.jsonl"))
    meta = read_json(export_dir / "export.json")
    assert isinstance(meta, dict)
    if sha256_bytes(payload) != meta["units_sha256"] or not meta["old_build_equals_v1"]:
        raise ValueError(f"{export_dir}: units sha differs from export.json, or the original rebuild != v1")
    p = meta["params"]
    prov = {"builder": p["builder"], **{k: p[k] for k in ("pins", "web", "chat", "candidates", "permissive", "strict",
                                                         "refined")},
            "side": "pool: sha256('generic-v1\\0side\\0' + group)[:8] % 10 == 0 (group = repo / meeting / unit id)",
            "order": "per source: sha256('generic-v1\\0order\\0' + uid) order (code: repos in that order of the repo "
                     "name, a repo's files contiguous in path order); web: the first 3000 candidates",
            **{k: meta[k] for k in ("web_excluded_rows", "decontam", "dropped", "per_key")},
            "rebuilt_original_sha256": meta["old_build_sha256"]}
    return _write_pin(rule.units, "units.jsonl", payload, prov,
                      f"{p['builder']} (fetch + scan + the pool side) of the legacy tree, exported by "
                      "scratchpads/cleanup/pool/old_units_export.py")


def render_chat_units(units: dict[str, list[Unit]], units_pin: str, rule: PoolRule, fmt: ChatFormat, tok: Any, *,
                      jobs: int | None = 1) -> dict[str, Any]:
    """``chat_render = "receiver"``: every unit of the chat family's sources re-rendered in ``fmt`` (in place; module
    doc of :mod:`kvt.data.chatunits`); a unit whose message text holds special tokens of ``tok`` is dropped (checked
    in ``jobs`` forked workers). Returns the provenance record."""
    from kvt.data.chatunits import parse_stored
    from kvt.data.fastbuild import pmap
    from kvt.models.chat import message_texts, plain_problems, unit_text

    n, dropped = 0, []
    for key in rule.sources.get("chat", ()):
        kept = []
        us = units.get(key, [])
        bad = pmap(lambda u: bool(plain_problems(tok, message_texts(parse_stored(units_pin, u.text)))), us, jobs)
        for u, b in zip(us, bad, strict=True):
            msgs = parse_stored(units_pin, u.text)
            if b:
                dropped.append(u.uid)
                continue
            kept.append(replace(u, text=unit_text(fmt, msgs)))
            n += 1
        units[key] = kept
    return {"format": fmt.name, "options": dict(fmt.chosen), "units": n, "dropped_special": dropped}


MULTICHAT_BUILDER_VERSION = 2
"""1 = every conversation tokenized (the v3 / v4 pins); 2 = the bounded walk (:func:`multichat_units`; same docs)."""


def token_bound(text: str, turns: int) -> int:
    """An upper bound on the tokens of ``text`` in any tokenizer kvt uses: its utf-8 bytes (a byte-level BPE token
    covers >= 1 byte; a sentencepiece piece >= 1 char) + 4 per turn + 4 (an inserted prefix space per piece between
    turn markers). :func:`multichat_units` asserts it on every text it tokenizes."""
    return len(text.encode("utf-8", "surrogatepass")) + 4 * turns + 4


def multichat_units(rule: PoolRule, fmt: ChatFormat, tok: Any, *, jobs: int | None = None,
                    counts: dict[str, int] | None = None) -> tuple[list[Unit], dict[str, Any]]:
    """The multichat family's units in the build's order (module doc): the conversations of ``rule.multichat
    ["units"]`` reaching ``doc_tokens`` tokens of ``tok`` as ``fmt``'s whole chat, longest first (ties: uid).

    Fast, same docs (builder version 2): the conversations are walked in descending order of an upper bound on
    their tokens (:func:`token_bound` of the rendered chat, computed in ``jobs`` forked workers) and tokenized in
    batches (workers again: the special-token check, then the count) until the ``docs_per_family``-th token count
    exceeds the next conversation's bound -- no conversation left can enter the docs, so they are the exhaustive
    rule's. (Ranking by chars and tokenizing a fixed 4 x quota is NOT exact here: dense chats reach 0.78 tokens /
    char.) ``counts`` (optional) receives ``{stripped text: tokens}`` and ``{max_chars-cut text: tokens}`` of every
    tokenized conversation, so the packing never re-tokenizes them. Returns (units, provenance record)."""
    from kvt.data.fastbuild import pmap
    from kvt.models.chat import Message, encode, message_texts, plain_problems, unit_text

    assert rule.multichat is not None
    pin = rule.multichat["units"]
    _man, sha, rows = read_pin(pin)
    quota = rule.docs_per_family

    def texts(r: Mapping[str, Any]) -> tuple[str, str, str]:
        """(unit text, its stripped text, the pool's max_chars cut of that)."""
        text = unit_text(fmt, [Message(m["role"], m["content"]) for m in r["messages"]])
        s = text.strip()
        return text, s, (truncate(s, rule.max_chars).strip() if rule.max_chars else s)

    def score(r: Mapping[str, Any]) -> tuple[int, int] | None:
        """None (special tokens), else the tokens of the stripped unit text and of its max_chars cut."""
        if plain_problems(tok, message_texts([Message(m["role"], m["content"]) for m in r["messages"]])):
            return None
        _t, s, cut = texts(r)
        n = len(encode(tok, s))
        return n, (n if cut == s else len(encode(tok, cut)))

    cand = [r for r in rows if r["chars"] + 16 * len(r["messages"]) >= rule.doc_tokens]   # (cannot reach otherwise)
    bounds = pmap(lambda r: token_bound(texts(r)[1], len(r["messages"])), cand, jobs, min_per_job=64)
    order = sorted(zip(bounds, cand, strict=True), key=lambda x: (-x[0], x[1]["uid"]))
    scored: list[tuple[int, str, Unit]] = []
    special: list[str] = []
    walked = 0

    def kth() -> int:
        return sorted((n for n, _u, _x in scored), reverse=True)[quota - 1] if len(scored) >= quota else -1

    while walked < len(order) and order[walked][0] >= kth():
        batch = [r for _b, r in order[walked: walked + max(8 * quota, walked)]]      # few rounds: each waits on its
        #                                                                                longest conversation
        walked += len(batch)
        for r, got in zip(batch, pmap(score, batch, jobs, min_per_job=1), strict=True):
            if got is None:
                special.append(r["uid"])
                continue
            (n, n_cut), (text, s, cut) = got, texts(r)
            if n > token_bound(s, len(r["messages"])):
                raise AssertionError(f"multichat {r['uid']}: {n} tokens exceed token_bound {token_bound(s, 0)}+")
            if counts is not None:
                counts[s], counts[cut] = n, n_cut
            if n >= rule.doc_tokens:
                scored.append((n, r["uid"], Unit(key=MULTICHAT_FAMILY, uid=r["uid"], source=r["source"], text=text,
                                                 license=r.get("license"))))
    scored.sort(key=lambda x: (-x[0], x[1]))
    rec = {"units": {"pin": pin, "sha256": sha}, "conversations": len(rows), "builder_version":
           MULTICHAT_BUILDER_VERSION, "dropped_special": special, "format": fmt.name, "options": dict(fmt.chosen),
           "chosen_tokens_min_max": ([scored[min(len(scored), quota) - 1][0], scored[0][0]] if scored else []),
           "walk": {"rule": "conversations in descending token_bound order (utf-8 bytes of the rendered chat + 4 per "
                            "turn + 4 >= its tokens), tokenized until the docs_per_family-th token count exceeds the "
                            "next bound: the docs of the exhaustive rule", "candidates": len(order),
                    "tokenized": walked, "reach_doc_tokens_tokenized": len(scored),
                    "next_bound": order[walked][0] if walked < len(order) else None}}
    return [u for _n, _uid, u in scored], rec


def build(pin: str, tok: Any, tokenizer: Mapping[str, str], rule: PoolRule, *, cut: Cut | None = None,
          fmt: ChatFormat | None = None, jobs: int | None = None) -> dict[str, Any]:
    """Build pool ``pin`` with ``tok`` from the units pin and write ``data/<pin>/`` on hot disk; returns its stats.
    ``tokenizer`` = ``{"model", "id", "fingerprint"}`` (recorded). A natural-mode rule (module doc) cuts each doc
    with ``cut`` (default: :func:`head_cut` on ``tok``'s counts and token offsets); its missing units pin is refused
    first, naming it. ``fmt`` = the build model's chat format (required by a ``chat_render = "receiver"`` rule).
    ``jobs`` = tokenizer workers (the multichat walk, one source's packing each; default ``min(cores, 32)``)."""
    from kvt.models.chat import encode

    if rule.natural:
        return _build_natural(pin, tok, tokenizer, rule, cut)
    units_pin = rule.units_for(pin)
    units_sha, units = read_units(units_pin)
    render: dict[str, Any] = {}
    if rule.chat_render is not None:
        if fmt is None:
            raise ValueError(f"pool build {pin!r}: the rule renders chat units in the receiver's format; pass fmt")
        render = render_chat_units(units, units_pin, rule, fmt, tok, jobs=jobs)
    retr_prov: dict[str, Any] = {}
    if rule.retrieval is not None:
        units[RETR_FAMILY], retr_prov = haystack_units(rule)
    mc_prov: dict[str, Any] = {}
    known: dict[str, int] = {}          # texts the multichat family already tokenized (never re-tokenized)
    if rule.multichat is not None:
        if fmt is None:
            raise ValueError(f"pool build {pin!r}: the multichat family renders chats in the build's format; pass fmt")
        units[MULTICHAT_FAMILY], mc_prov = multichat_units(rule, fmt, tok, jobs=jobs, counts=known)
    known.update(prefetch_counts(units, rule, lambda t: len(encode(tok, t)), jobs))
    rows = pool_rows(units, lambda t: known[t] if t in known else len(encode(tok, t)), rule, jobs=jobs)
    facts = [{"id": r["id"], "row": r["row"], **r.pop("facts")} for r in rows if "facts" in r]
    payload = encode_rows(rows)
    lic = {u.uid: u.license for us in units.values() for u in us}

    def of(f: str) -> list[dict[str, Any]]:
        return [r for r in rows if r["family"] == f]

    stats = {f: {"docs": len(of(f)), "units": sum(len(r["parts"]) for r in of(f)),
                 "tokens_min_max": [min(r["n_tokens"] for r in of(f)), max(r["n_tokens"] for r in of(f))],
                 "sources": dict(Counter(r["source"] for r in of(f)))} for f in rule.families}
    if rule.retrieval is not None:   # (generic-mix-v1's manifest stays as it was built)
        for f in rule.families:
            stats[f]["tokens_total"] = sum(r["n_tokens"] for r in of(f))
    prov = {**rule.provenance(), "units": {"pin": units_pin, "sha256": units_sha},
            "count_tokenizer": dict(tokenizer), "strata": stats, **({"chat_render_build": render} if render else {}),
            **({"multichat_build": mc_prov} if mc_prov else {}),
            "licenses": dict(Counter(lic[p] for r in rows for p in r["parts"] if lic.get(p) is not None))}
    extra = None
    if rule.retrieval is not None:
        prov["retrieval_build"] = {**retr_prov, "records_per_doc_min_max": [min(x["records"] for x in facts),
                                                                             max(x["records"] for x in facts)],
                                   "density_min_max": [min(x["density_tokens_per_record"] for x in facts),
                                                       max(x["density_tokens_per_record"] for x in facts)],
                                   "sidecar": "retrieval_docs.json: per retrieval doc id, row, haystack, density, "
                                              "records, fact groups (subtype, would-be question / answer), offsets"}
        extra = {"retrieval_docs.json": (json.dumps(facts, ensure_ascii=False, indent=0) + "\n").encode("utf-8")}
    _write_pin(pin, f"{pin}.jsonl", payload, prov, f"kvt.data.pool build {pin} (tokenizer {tokenizer['model']})",
               extra)
    return {"pin": pin, "sha256": sha256_bytes(payload), "strata": stats}


def natural_units_missing(rule: PoolRule) -> str | None:
    """Why a natural-mode rule's units pin cannot be read (None: it is on hot disk, or the rule is packed)."""
    man = paths.hot(paths.data_manifest_rel(rule.units))
    if not rule.natural or man.is_file():
        return None
    return (f"its units pin {rule.units!r} is not on hot disk ({man} missing): the natural long-document units "
            "(one row per natural document: key / uid / source / text / license / side) are not built yet. Pin "
            f"data/{rule.units} first (the rule file's header says what it holds), then build this pool")


def _build_natural(pin: str, tok: Any, tokenizer: Mapping[str, str], rule: PoolRule, cut: Cut | None
                   ) -> dict[str, Any]:
    """:func:`build` of a natural-mode rule: rows, per-family stats with the shortfalls, the pin."""
    import statistics

    from kvt.models.chat import encode

    why = natural_units_missing(rule)
    if why is not None:
        raise FileNotFoundError(f"pool build {pin!r}: {why}")
    rule, pairs = resolve_doc_tokens(rule, pin)
    units_sha, units = read_units(rule.units)
    if cut is None:
        count, offs = (lambda t: len(encode(tok, t))), offsets_of(tok)

        def cut(text: str, n: int) -> tuple[str, int] | None:
            return head_cut(text, n, count, offs)

    rows, scan = natural_rows(units, cut, rule)
    lic = {u.uid: u.license for us in units.values() for u in us}
    stats: dict[str, Any] = {}
    for f in rule.families:
        of = [r for r in rows if r["family"] == f]
        nat = [r["natural_chars"] for r in of]
        stats[f] = {"docs": len(of), **scan[f],
                    "tokens_min_max": [min(r["n_tokens"] for r in of), max(r["n_tokens"] for r in of)] if of else [],
                    "tokens_total": sum(r["n_tokens"] for r in of),
                    "natural_chars_min_median_max": [min(nat), int(statistics.median(nat)), max(nat)] if nat else [],
                    "sources": dict(Counter(r["source"] for r in of))}
    short = {f: {"wanted": s["wanted"], "found": s["found"]} for f, s in scan.items() if s["found"] < s["wanted"]}
    prov = {**rule.provenance(), "doc_tokens_pairs": pairs, "units": {"pin": rule.units, "sha256": units_sha},
            "count_tokenizer": dict(tokenizer), "strata": stats, "shortfalls": short,
            "licenses": dict(Counter(lic[p] for r in rows for p in r["parts"] if lic.get(p) is not None)),
            "licenses_unrecorded": sum(lic.get(p) is None for r in rows for p in r["parts"])}
    payload = encode_rows(rows)
    _write_pin(pin, f"{pin}.jsonl", payload, prov,
               f"kvt.data.pool build {pin} (natural mode, tokenizer {tokenizer['model']})")
    return {"pin": pin, "sha256": sha256_bytes(payload), "doc_tokens": rule.doc_tokens, "strata": stats,
            "shortfalls": short}


def haystack_candidates(haystack_pin: str, *, salt: str, sides: Sequence[str], exclude_prompt_pins: Sequence[str],
                        exclude_pool_pins: Sequence[str], keys: Sequence[str] = ("web",)
                        ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The candidate documents of a generated family: the ``keys`` rows (default the FineWeb-long ``web`` rows: the
    pool's retrieval docs, the self-study ``copy`` family; the self-study ``tasks`` family also takes ``code`` and
    ``dialogue``) of ``haystack_pin`` on ``sides``, minus every unit used by a row of ``exclude_prompt_pins`` (web: the
    doc of a web / retrieval / copy row; code: the repo of a code row; dialogue: the meeting of a dialogue row) and
    every part of ``exclude_pool_pins`` (pins missing on hot disk are refused); a unit group (code: a repo) with any
    excluded unit is excluded whole. Order: ``sha256(salt \\0 haystack \\0 group)``, a group's units contiguous in pin
    order (web / dialogue: group = uid). Returns (units-pin rows, info)."""
    import hashlib

    _man, sha, rows = read_pin(str(haystack_pin))
    fams = {"web": HAYSTACK_FAMILIES, "code": ("code",), "dialogue": ("dialogue",)}
    if any(k not in fams for k in keys):
        raise ValueError(f"haystack_candidates: keys must be among {sorted(fams)}, got {keys}")
    want = {f for k in keys for f in fams[k]}
    excl: set[str] = set()
    for pp in exclude_prompt_pins:
        _m, _s, prow = read_pin(str(pp), "contexts.jsonl")
        excl |= {x["id"].split(":", 1)[1].rsplit("#", 1)[0] for x in prow if x["family"] in want}
    n_prompt = len(excl)
    for pp in exclude_pool_pins:
        _m, _s, prow = read_pin(str(pp))
        excl |= {p for x in prow for p in x["parts"]}
    side_set, key_set = set(sides), set(keys)
    mine = [x for x in rows if x["key"] in key_set]
    bad_groups = {x["group"] for x in mine if x["uid"] in excl or x["group"] in excl}
    us = [(i, x) for i, x in enumerate(mine) if x["side"] in side_set and x["group"] not in bad_groups]
    us.sort(key=lambda ix: (hashlib.sha256("\0".join((str(salt), "haystack", ix[1]["group"])).encode()).hexdigest(),
                            ix[0]))
    info = {"haystack_pin": haystack_pin, "haystack_sha256": sha, "candidates": len(us),
            "excluded_prompt_docs": n_prompt, "excluded_total": len(excl)}
    if tuple(keys) != ("web",):
        info["keys"] = list(keys)
        info["candidates_by_key"] = dict(Counter(x["key"] for _i, x in us))
        info["excluded_groups_by_key"] = dict(Counter(x["key"] for x in mine
                                                      if x["group"] in bad_groups and x["side"] in side_set))
    return [x for _i, x in us], info


def haystack_units(rule: PoolRule) -> tuple[list[Unit], dict[str, Any]]:
    """The retrieval family's candidate haystacks (``[retrieval]`` of the rule): :func:`haystack_candidates` of its
    ``haystack_pin`` / ``sides`` / ``exclude_prompt_pins`` / ``exclude_pool_pins`` / ``salt``, as units."""
    r = rule.retrieval
    assert r is not None
    rows, info = haystack_candidates(str(r["haystack_pin"]), salt=str(r["salt"]), sides=list(r["sides"]),
                                     exclude_prompt_pins=list(r["exclude_prompt_pins"]),
                                     exclude_pool_pins=list(r["exclude_pool_pins"]))
    return [Unit(key=RETR_FAMILY, uid=x["uid"], source="fineweb", text=x["text"]) for x in rows], info


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kvt.data.pool", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("pin-units", help="pin the original builder's exported pool-side units")
    u.add_argument("export_dir", type=Path)
    u.add_argument("--rule", required=True, help="configs/pools/<rule>.toml naming the units pin")
    b = sub.add_parser("build", help="build one pool pin of the rule's builds with its tokenizer")
    b.add_argument("pin")
    b.add_argument("--rule", required=True, help="configs/pools/<rule>.toml (explicit: no default rule or tokenizer; "
                                                 "the pin's model comes from the rule's [builds])")
    b.add_argument("--cache-dir", type=Path, required=True, help="HF hub cache holding the tokenizer files")
    b.add_argument("--jobs", type=int, default=None, help="tokenizer workers (default min(cores, 32); same docs at any)")
    a = ap.parse_args(argv)
    rule = load_rule(a.rule)
    if a.cmd == "build" and a.pin not in rule.builds:
        ap.error(f"pin {a.pin!r} is not a build of pools/{a.rule}.toml ({sorted(rule.builds)})")
    if a.cmd == "pin-units":
        print(pin_units(a.export_dir, rule))
        return 0
    why = natural_units_missing(rule)
    if why is not None:
        ap.error(f"pool build {a.pin!r} (rule {a.rule}): {why}")
    from kvt.config.load import load_model
    from kvt.models.chat import for_spec
    from kvt.models.registry import load_tokenizer, tokenizer_fingerprint

    spec = load_model(rule.builds[a.pin])
    tok = load_tokenizer(spec, cache_dir=a.cache_dir)
    out = build(a.pin, tok, {"model": spec.name, "id": f"{spec.tokenizer_id}@{spec.tokenizer_revision}",
                             "fingerprint": tokenizer_fingerprint(tok)}, rule, fmt=for_spec(spec), jobs=a.jobs)
    print(json.dumps(out, indent=1))
    for f, s in out.get("shortfalls", {}).items():
        print(f"SHORTFALL {a.pin} {f}: {s['found']} of {s['wanted']} docs reach {out['doc_tokens']} tokens",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
