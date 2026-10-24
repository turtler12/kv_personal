"""Stage-2 self-study prompt sets of the generic-v1 split, one build per receiver tokenizer + chat format (and, under
the budget rule, context length L and answer budget A)::

    python -m kvt.data.selfstudy_build build --model mistral-128b --context-len 9216 --answers-cap 1024 \\
        --length-rule v1 --pool-pin generic-mix-v2-mistral-128b --out-pin generic-selfstudy-v2-mistral-128b \\
        --cache-dir $HF_HUB_CACHE --config-out configs/prompts/generic-selfstudy-v2-mistral-128b.toml   # a pair's set
    python -m kvt.data.selfstudy_build build --model qwen3-8b --context-len 32768 --answers-cap 1024 \\
        --length-rule budget --pool-pin generic-mix-v1 --out-pin <pin> --cache-dir $HF_HUB_CACHE   # (L, A) budget rule
    python -m kvt.data.selfstudy_build check-v1 --cache-dir $HF_HUB_CACHE      # LEGACY v1 reproduction proof only
    python -m kvt.data.selfstudy_build pin-units <export_dir>                   # once: the units pin (see below)
    python -m kvt.data.selfstudy_build build ... --select long [--min-context-tokens M]   # whole long documents
    python -m kvt.data.selfstudy_build pin-units --long <export_dir>            # once: the long units pin
    python -m kvt.data.selfstudy_build build ... --length-rule budget --add-family retrieval|copy|chain|tasks
    python -m kvt.data.selfstudy_build pin-chat-units <am-qwen3 draw.jsonl>     # once: the tasks family's chat units
    python -m kvt.data.selfstudy_build add-multichat --model M --base <v1 / v2 set> --pool-pin <v3 pool> \\
        --context-len 32768 --answers-cap 1024 --out-pin generic-selfstudy-v3-<r>   # + the multichat family (D43)

**Per-pair sets** (lily-merge 2026-10-23, decision 4): ``--length-rule v1`` = v1's own rule (:class:`LegacyV1Fit`)
with every count in the receiver's tokenizer and chat head (a Qwen3 receiver reproduces ``generic-selfstudy-v1`` byte
for byte), ``--pool-pin`` = the pair's stage-1 pool pin, whose documents are left out BY IDENTITY (uid / group,
:func:`pool_exclusion`; nothing re-tokenized, D19), and a row whose text encodes to special tokens of the receiver's
tokenizer is not built (the next unit is taken; counted).

It is the old ``kvt.generic_data.selfstudy_rows_for`` / ``build_selfstudy`` (the builder of ``generic-selfstudy-v1``)
with ONE thing changed, the length rule:

* **Units** = the units pin ``data/generic-selfstudy-units-v1/units.jsonl``: every kept candidate unit of the SELF-STUDY
  side of the generic-v1 split (sources, pins, filters, decontamination, side split and unit order of the old builder),
  exported by ``scripts/selfstudy_units_export.py`` from the legacy tree after its rebuild of v1 matched the legacy
  file. Tokenizer-free: every build reads the same units.
* **Templates, assignment, assembly, families, thinking flags** = ``configs/prompts/generic-selfstudy-v1.toml``
  (:data:`TEMPLATE_SET`); row ids ``<family>:<unit id>#<chunk index>``; 1,380 rows = 276 per family interleaved
  (row i = FAMILIES[i % 5]), the first 100 held out; MIN_CONTEXT; the 'complete' line cut; the dialogue fill rules;
  at most 8 dialogue chunk rounds; puzzle sources in rotation.
* **Length** (:class:`BudgetFit`): a row's WHOLE prompt -- the receiver's chat head for the row's (mapped) thinking
  flag + context + "\\n\\n" + instruction + the assistant-open tail (Qwen3 thinking-off: the empty think block),
  i.e. ``user_ids(...) + tail_ids(...)`` of ``kvt.models.chat`` exactly as ``kvt.gen.answers`` feeds the receiver --
  is at most ``L - A`` tokens of the receiver's own tokenizer. Code files / meeting segments are packed while the sum
  of their token counts stays within the row's context budget (``L - A`` minus the prompt of an empty context with the
  row's hashed template, fill values empty); code / dialogue / web contexts are then cut by the old ``head_tokens``
  rule against the whole prompt (decode the first budget tokens, cut at the last newline, else the last '. ', when it
  lies in the second half, right-strip, shrink by 5% until the whole prompt fits); puzzle problems and chat prefixes
  are never cut: a row whose whole prompt exceeds ``L - A`` is not built (the next unit is taken), as v1 did with
  8,192 / 7,500. :class:`LegacyV1Fit` is v1's rule (context cap 7,500, ``head + text`` <= 8,192, chat <= 7,500, Qwen3
  head, no tail), kept to prove the port: ``check-v1`` must reproduce the ``generic-selfstudy-v1`` pin byte for byte.

**Selection** (``--select``): ``natural`` = v1's (code files / meeting segments packed up to the row's context budget,
dialogue in chunk rounds; units = the v1 units pin). ``long`` = like stage 1's fixed-length docs: every code / web /
dialogue row is ONE whole, naturally long document -- a repo's files (path order, v1's '# file:' text), a FineWeb-long
doc, or a meeting's segments in order -- whose natural length (receiver tokens of the joined document) is at least
``--min-context-tokens`` (default: the row's context budget, so every such row is cut to ~L - A by the cut rule),
taken in candidate (hash) order from the widened long units pin ``generic-selfstudy-long-units-v1`` (code shards
0-63, every FineWeb-long pool doc, self-study + stream sides, never the pool side; same filters / decontamination,
``scripts/selfstudy_long_units_export.py``). A family that cannot fill its 276 rows that way takes the longest
remaining candidates (counted as fallback / below-budget rows). Row id ``<family>:<unit>#0``; rows in candidate order;
puzzle / chat rows exactly v1's. (A later per-row target-length mix would replace the single minimum.)

Output: ``data/<pin>/{contexts.jsonl, MANIFEST.json}`` on hot disk in the v1 pin format (rows ``{id, family, context,
fill}``; manifest: pin, files with size + sha256, provenance (== the TOML's ``[provenance]``), source, created, stats)
and the prompt-set TOML (``--config-out``): v1's families / templates / assign / assemble with this build's provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import textwrap
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from kvt import paths
from kvt.config.schema import InstructionTemplate, PromptSetConfig
from kvt.data.chatunits import parse_stored, stored_format
from kvt.data.prompts import _fields, _template
from kvt.data.sources import read_pin
from kvt.store.atomic import read_bytes, read_json, sha256_bytes, write_bytes_atomic, write_json_atomic

__all__ = ["BudgetFit", "LegacyV1Fit", "build_rows", "config_toml", "main", "provenance", "read_units"]

UNITS_PIN = "generic-selfstudy-units-v1"
TEMPLATE_SET = "generic-selfstudy-v1"
FAMILIES = ("code", "dialogue", "web", "puzzle", "chat")
PUZZLE_SOURCES = ("openthoughts", "kk", "fld")
MIN_CONTEXT = {"code": 512, "dialogue": 1_024, "web": 1_024, "puzzle": 1, "chat": 1}
DIALOGUE_ROUNDS = 8
N_ROWS, N_HELDOUT = 1_380, 100
SALT = "generic-v1"
LEGACY_HEAD = "<|im_start|>user\n"       # the AM prefixes' (legacy Qwen3) user head; v1's chat head
V1_CONTEXT_CAP, V1_MAX_PROMPT = 7_500, 8_192

Count = Callable[[str], int]


def _h(*parts: str) -> str:
    return hashlib.sha256("\0".join((SALT, *parts)).encode()).hexdigest()


def user_text(family: str, context: str, instruction: str) -> str:
    """The user-turn text of a row (old ``_prompt`` without the head): chat = the context verbatim; else the
    right-stripped context + a blank line + the instruction (== the TOML's assembly over the stored context)."""
    if family == "chat":
        return context
    return context.rstrip() + ("\n\n" + instruction if instruction else "")


def head_cut(tok: Any, text: str, limit: int, fits: Callable[[str], bool]) -> str:
    """The old ``generic_data.head_tokens`` cut: decode the first ``limit`` tokens, cut at the last newline (else the
    last '. ') when it lies in the second half, right-strip, then shrink by 5% until ``fits``."""
    ids = tok.encode(text, add_special_tokens=False)
    cut = tok.decode(ids[: max(limit, 1)])
    for sep in ("\n", ". "):
        j = cut.rfind(sep)
        if j >= len(cut) // 2:
            cut = cut[: j + len(sep)].rstrip()
            break
    while not fits(cut):
        cut = cut[: int(len(cut) * 0.95)]
    return cut


# ------------------------------------------------------------------------------------------------- length rules
class LegacyV1Fit:
    """generic-selfstudy-v1's length rule (old CONTEXT_TOKENS = 7,500 / MAX_PROMPT = 8,192, no tail): contexts cut to
    <= 7,500 tokens, ``head + user text`` <= 8,192 tokens, a chat prefix over 7,500 skipped. ``head(family)`` = the
    user head the rule counts: v1's own Qwen3 head (default; :func:`check_v1`, the legacy reproduction proof), or the
    RECEIVER's ``ChatFormat.head_for(row thinking flag)`` (``--length-rule v1``, the per-pair v2 sets of lily-merge
    2026-10-23: v1's rule with every count in the receiver's own tokenizer and chat head; a Qwen3 receiver reproduces
    v1 byte for byte). :class:`BudgetFit` is the parametric (L, A) rule."""

    name = "v1"

    def __init__(self, tok: Any, head: Callable[[str], str] | None = None) -> None:
        self.tok = tok
        self.head = head or (lambda _family: LEGACY_HEAD)
        self.special: list[str] = []          # row ids skipped: their text encodes to special tokens (_make_row)

    def count(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False))

    def prompt_tokens(self, family: str, context: str, instruction: str) -> int:
        return self.count(self.head(family) + user_text(family, context, instruction))

    def pack_cap(self, family: str, instruction: str) -> int:
        return V1_CONTEXT_CAP

    def cut(self, family: str, text: str, instruction: str) -> str:
        if self.count(text) <= V1_CONTEXT_CAP:
            return text
        return head_cut(self.tok, text, V1_CONTEXT_CAP, lambda c: self.count(c) <= V1_CONTEXT_CAP)

    def fits(self, family: str, context: str, instruction: str) -> bool:
        n = self.prompt_tokens(family, context, instruction)
        return n <= V1_MAX_PROMPT and not (family == "chat" and n > V1_CONTEXT_CAP)


class BudgetFit:
    """The parametric rule (module doc): whole prompt (receiver head + user text + assistant-open tail, the row's
    mapped thinking flag) <= ``context_len - answers_cap`` tokens of the receiver's tokenizer."""

    name = "budget"

    def __init__(self, tok: Any, fmt: Any, thinking: Mapping[str, bool], context_len: int, answers_cap: int) -> None:
        from kvt.models.chat import tail_ids

        if not 0 < answers_cap < context_len:
            raise ValueError(f"answers_cap {answers_cap} must lie in (0, context_len {context_len})")
        self.tok, self.fmt, self.thinking = tok, fmt, dict(thinking)
        self.budget = context_len - answers_cap
        self.special: list[str] = []          # row ids skipped: their text encodes to special tokens (_make_row)
        self.tail = {f: len(tail_ids(fmt, tok, t)) for f, t in self.thinking.items()}

    def count(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False))

    def prompt_tokens(self, family: str, context: str, instruction: str) -> int:
        from kvt.models.chat import user_ids

        ids = user_ids(self.fmt, self.tok, user_text(family, context, instruction), thinking=self.thinking[family])
        return len(ids) + self.tail[family]

    def pack_cap(self, family: str, instruction: str) -> int:
        return self.budget - self.prompt_tokens(family, "", instruction)

    def cut(self, family: str, text: str, instruction: str) -> str:
        if self.prompt_tokens(family, text, instruction) <= self.budget:
            return text
        return head_cut(self.tok, text, self.pack_cap(family, instruction),
                        lambda c: self.prompt_tokens(family, c, instruction) <= self.budget)

    def fits(self, family: str, context: str, instruction: str) -> bool:
        return self.prompt_tokens(family, context, instruction) <= self.budget

    def chat_prompt_tokens(self, family: str, history: Sequence[Mapping[str, str]], instruction: str) -> int:
        """The whole prompt of a chat row (real prior turns + the instruction as a new user turn + the assistant-open
        tail): ``kvt.models.chat.conversation_ids`` in the receiver's tokenizer and format."""
        from kvt.models.chat import Message, conversation_ids

        ids, _split = conversation_ids(self.fmt, self.tok, [Message.of(m) for m in history], instruction,
                                       thinking=self.thinking[family])
        return len(ids)

    def history_tokens(self, family: str, history: Sequence[Mapping[str, str]]) -> int:
        """The tokens of prior turns as the receiver renders them before a new user turn (without the opener)."""
        from kvt.models.chat import Message

        flag = self.thinking[family]
        text = self.fmt.render([Message.of(m) for m in history], thinking=flag, then_user=True)
        return self.count(text[len(self.fmt.opener(flag)):])

    def history_ladder(self, family: str, history: Sequence[Mapping[str, str]], cap: int) -> dict[int, int]:
        """Fast :meth:`history_tokens` of ``history[:2k]`` for k = 1, 2, ... until one reaches ``cap``, each exchange
        tokenized once: the render of k + 1 exchanges extends the render of k (every turn before a new user turn
        renders alike) and the extension's tokens are added -- exact when it opens at a token boundary (a turn
        marker; ``kvt.data.multichat.stage2_rows`` checks it against the exact counts). A render that does not
        extend the previous one is counted whole."""
        from kvt.models.chat import Message

        flag = self.thinking[family]
        op = len(self.fmt.opener(flag))
        msgs = [Message.of(m) for m in history]
        out: dict[int, int] = {}
        prev, total = "", 0
        for k in range(1, len(msgs) // 2 + 1):
            text = self.fmt.render(msgs[: 2 * k], thinking=flag, then_user=True)[op:]
            total = total + self.count(text[len(prev):]) if text.startswith(prev) else self.count(text)
            out[k], prev = total, text
            if total >= cap:
                break
        return out

    def chat_prompt_estimate(self, family: str, ask: str, history_tokens: int) -> int:
        """Fast :meth:`chat_prompt_tokens` from the history's :meth:`history_tokens`: the opener's tokens + the
        history's + those of the new user turn with the assistant opening (``conversation_ids``'s ``rest``) -- exact
        when the pieces meet at token boundaries (turn markers; ``kvt.data.multichat.stage2_rows`` checks it)."""
        from kvt.models.chat import _strip

        flag = self.thinking[family]
        rest = self.fmt.user_open + _strip(ask, self.fmt.user_strip) + self.fmt.assistant_open(flag)
        return self.count(self.fmt.opener(flag)) + history_tokens + self.count(rest)


Fit = LegacyV1Fit | BudgetFit


def base_user_tokens(cfg: PromptSetConfig, fmt: Any, tok: Any, thinking: Mapping[str, bool],
                     rows: Sequence[Mapping[str, Any]], jobs: int | None = None) -> list[int]:
    """The user-turn tokens (``user_ids`` of the assembled context + instruction, the row's thinking flag) of every
    base row, in ``jobs`` forked workers (fast builds: the added-family builders' whole-set stats)."""
    from kvt.data.fastbuild import pmap
    from kvt.data.prompts import assemble
    from kvt.models.chat import user_ids

    def one(r: Mapping[str, Any]) -> int:
        a = assemble(cfg, r)
        return len(user_ids(fmt, tok, a.context + a.instruction, thinking=thinking[r["family"]]))

    return pmap(one, rows, jobs)


# ------------------------------------------------------------------------------------------------- units
def read_units(pin: str = UNITS_PIN) -> tuple[str, dict[str, list[dict[str, Any]]]]:
    """(units file sha256, unit rows per source key in their fixed order)."""
    _man, sha, rows = read_pin(pin)
    out: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        out.setdefault(r["key"], []).append(r)
    return sha, out


def _speaker(text: str) -> str | None:
    c = Counter(m.group(1) for m in re.finditer(r"^(Speaker \d+):", text, re.M))
    return c.most_common(1)[0][0] if c else None


def _topic(refs: Sequence[str]) -> str | None:
    for r in refs:
        w = re.sub(r"\s+", " ", r).strip().rstrip(".;:,").split(" ")
        if len(w) >= 4:
            t = " ".join(w[:14]).rstrip(".;:,")
            return t[0].lower() + t[1:] if not t[:2].isupper() else t
    return None


def _hashed(cfg: PromptSetConfig, family: str, rid: str) -> InstructionTemplate:
    """The template the hash picks for ``rid``, before the missing-fill fallback."""
    a, ts = cfg.assign, cfg.families[family].templates
    return ts[int(hashlib.sha256("\0".join((a.salt, a.tag, rid)).encode()).hexdigest(), 16) % len(ts)]


@dataclass
class Built:
    id: str
    family: str
    source: str
    template: str
    context: str              # as stored in the pin (non-chat right-stripped; chat verbatim)
    fill: dict[str, str]
    prompt_tokens: int
    context_tokens: int
    meta: dict[str, Any] = field(default_factory=dict)   # long selection: side, shards, natural length, ...

    def pin_row(self) -> dict[str, Any]:
        return {"id": self.id, "family": self.family, "context": self.context, "fill": self.fill}


def _instruction(cfg: PromptSetConfig, fam: str, rid: str, fill: Mapping[str, str] | None = None) -> str:
    """The row's instruction; ``fill=None``: the packing / budget estimate (hashed template, fill values empty)."""
    if fill is None:
        t = _hashed(cfg, fam, rid)
        return t.text.format(**{f: "" for f in _fields(t.text)})
    t = _template(cfg, fam, rid, fill)
    return t.text.format(**{f: fill[f] for f in _fields(t.text)})


def _make_row(fam: str, uid: str, source: str, context: str, idx: int, fill: Mapping[str, str], fit: Fit,
              cfg: PromptSetConfig) -> Built | None:
    """One row (old ``selfstudy_rows_for.add``): template + fill, the 'complete' line cut, MIN_CONTEXT and the length
    check; None = not built."""
    rid = f"{fam}:{uid}#{idx}"
    t = _template(cfg, fam, rid, fill)
    fill = {f: fill[f] for f in _fields(t.text)}
    ins = t.text.format(**fill)
    if t.name == "complete":  # cut the context's last file at a line, 50-80% of the way (hash-determined)
        lines = context.split("\n")
        frac = 0.5 + 0.3 * (int(_h("cut", rid)[:8], 16) % 1000) / 1000
        context = "\n".join(lines[: max(1, int(len(lines) * frac))])
    n_ctx = fit.count(context)
    if n_ctx < MIN_CONTEXT[fam] or not fit.fits(fam, context, ins):
        return None
    from kvt.models.chat import plain_problems

    if plain_problems(fit.tok, [context, ins]):   # turn markers come from the chat format only (the loader's guard)
        fit.special.append(rid)
        return None
    stored = context if fam == "chat" else context.rstrip()
    return Built(rid, fam, source, t.name, stored, fill, fit.prompt_tokens(fam, context, ins), n_ctx)


def family_rows(fam: str, units: Any, need: int, fit: Fit, cfg: PromptSetConfig) -> list[Built]:
    """``need`` rows of one family from its self-study units, in unit order (old ``selfstudy_rows_for``)."""
    out: list[Built] = []

    def add(uid: str, source: str, context: str, idx: int, fill: Mapping[str, str]) -> bool:
        row = _make_row(fam, uid, source, context, idx, fill, fit, cfg)
        if row is not None:
            out.append(row)
        return row is not None

    def instruction(rid: str, fill: Mapping[str, str] | None = None) -> str:
        return _instruction(cfg, fam, rid, fill)

    if fam == "code":
        by_repo: dict[str, list[dict[str, Any]]] = {}
        for u in units:
            by_repo.setdefault(u["group"], []).append(u)
        ntok: dict[str, int] = {}
        for repo, us in by_repo.items():
            if len(out) >= need:
                break
            rid = f"code:{repo}#0"
            ins = instruction(rid, {})
            cap = fit.pack_cap(fam, ins)
            text, n = "", 0
            for i, u in enumerate(us):
                if u["uid"] not in ntok:
                    ntok[u["uid"]] = fit.count(u["text"].strip())
                if n + ntok[u["uid"]] > cap and i:
                    break
                text = (text + "\n\n" + u["text"]) if text else u["text"]
                n += ntok[u["uid"]]
            add(repo, "github-code-clean", fit.cut(fam, text, ins), 0, {})
    elif fam == "dialogue":
        seg_tok: dict[tuple[str, int], int] = {}
        chunks: dict[str, list[tuple[list[str], list[str]] | None]] = {}

        def chunk_of(u: dict[str, Any], j: int) -> tuple[list[str], list[str]] | None:
            """Chunk ``j`` of meeting ``u``: consecutive segments while the token sum stays within chunk j's
            context budget (the first segment always); chunk j starts where chunk j - 1 ended."""
            segs, have = u["segments"], chunks.setdefault(u["uid"], [])
            while len(have) <= j:
                start = sum(len(c[0]) for c in have if c)
                if start >= len(segs) or (have and have[-1] is None):
                    have.append(None)
                    continue
                cap = fit.pack_cap(fam, instruction(f"dialogue:{u['uid']}#{len(have)}"))
                texts, refs, n = [], [], 0
                while start < len(segs):
                    key = (u["uid"], start)
                    if key not in seg_tok:
                        seg_tok[key] = fit.count(segs[start]["text"])
                    if texts and n + seg_tok[key] > cap:
                        break
                    texts.append(segs[start]["text"])
                    refs.append(segs[start]["reference"])
                    n += seg_tok[key]
                    start += 1
                have.append((texts, refs))
            return have[j]

        for rnd in range(DIALOGUE_ROUNDS):  # first chunk of every meeting, then second chunks, ...
            for u in units:
                if len(out) >= need:
                    break
                got = chunk_of(u, rnd)
                if not got:
                    continue
                joined, refs = "\n\n".join(got[0]), got[1]
                rid = f"dialogue:{u['uid']}#{rnd}"
                fill = {"speaker": _speaker(joined) or "", "topic": _topic(refs) or ""}
                for _ in range(4):  # the fill is read from the CUT text (v1); iterate until the instruction is stable
                    text = fit.cut(fam, joined, instruction(rid, fill))
                    new = {"speaker": _speaker(text) or "", "topic": fill["topic"]}
                    if new == fill:
                        break
                    fill = new
                add(u["uid"], "meetingbank", text, rnd, fill)
            if len(out) >= need:
                break
    elif fam == "web":
        for u in units:
            if len(out) >= need:
                break
            rid = f"web:{u['uid']}#0"
            add(u["uid"], "fineweb", fit.cut(fam, u["text"], instruction(rid, {})), 0, {})
    elif fam == "puzzle":
        it: dict[str, Iterator[dict[str, Any]]] = {s: iter(units[s]) for s in PUZZLE_SOURCES}
        j, dry = 0, set()
        while len(out) < need and len(dry) < len(PUZZLE_SOURCES):
            s = PUZZLE_SOURCES[j % len(PUZZLE_SOURCES)]
            j += 1
            for u in it[s]:
                if add(u["uid"], s, u["problem"], 0, {}):
                    break
            else:
                dry.add(s)
    elif fam == "chat":
        for u in units:
            if len(out) >= need:
                break
            head = stored_format(UNITS_PIN).head          # the units pin's stored format (data_tokenizers.toml)
            if not u["prefix"].startswith(head):
                raise ValueError(f"chat unit {u['uid']}: prefix does not open with its stored user head {head!r}")
            add(u["uid"], "am-qwen3", u["prefix"][len(head):], 0, {})
    if len(out) < need:
        raise RuntimeError(f"self-study {fam}: only {len(out)} rows (need {need})")
    return out


LONG_UNITS_PIN = "generic-selfstudy-long-units-v1"
LONG_FAMILIES = ("code", "web", "dialogue")   # document families of --select long; puzzle / chat stay v1's


@dataclass
class Doc:
    """One whole source document of a long-selection family: a repo's files / a FineWeb doc / a meeting's segments,
    joined by a blank line, in candidate (hash) order."""

    index: int
    uid: str                         # the row-id unit: repo (code), FineWeb uid, meeting uid
    source: str
    side: str
    parts: list[str]
    refs: list[str]                  # dialogue segment references (topic fill)
    shards: list[int]                # code: the shard of each file

    def text(self) -> str:
        return "\n\n".join(self.parts)


def long_docs(fam: str, units: Sequence[Mapping[str, Any]]) -> list[Doc]:
    """The candidate documents of a family in unit order (code: a repo's files in path order, as v1)."""
    if fam == "code":
        by_repo: dict[str, list[Mapping[str, Any]]] = {}
        for u in units:
            by_repo.setdefault(u["group"], []).append(u)
        return [Doc(i, repo, "github-code-clean", us[0]["side"], [u["text"] for u in us], [],
                    [int(u["shard"]) for u in us]) for i, (repo, us) in enumerate(by_repo.items())]
    if fam == "web":
        return [Doc(i, u["uid"], "fineweb", u["side"], [u["text"]], [], []) for i, u in enumerate(units)]
    if fam == "dialogue":
        return [Doc(i, u["uid"], "meetingbank", u["side"], [s["text"] for s in u["segments"]],
                    [s["reference"] for s in u["segments"]], []) for i, u in enumerate(units)]
    raise ValueError(f"--select long has no document family {fam!r}")


def natural_tokens(fit: Fit, text: str, need: int) -> tuple[int, bool]:
    """(tokens, exact) of a document: exact when it is short; else the count of a long head that already reaches
    ``need`` (a lower bound: the document is at least that long)."""
    lim = 6 * need
    if len(text) > lim:
        n = fit.count(text[:lim])
        if n >= need:
            return n, False
    return fit.count(text), True


def long_family_rows(fam: str, units: Sequence[Mapping[str, Any]], need: int, fit: Fit, cfg: PromptSetConfig,
                     min_context_tokens: int | None) -> tuple[list[Built], dict[str, Any]]:
    """``need`` rows of a document family under ``--select long`` (module doc): one whole document per row (row id
    ``<family>:<unit>#0``), eligible when its natural length >= the minimum (``min_context_tokens``, default the row's
    context budget), taken in candidate order; when fewer than ``need`` are eligible, the longest remaining documents
    (ties: candidate order) fill up. Rows are in candidate order. Returns (rows, counts)."""
    docs = long_docs(fam, units)
    info: list[tuple[Doc, str, int, int, bool, int]] = []      # doc, text, natural, budget, exact, threshold

    def row_of(d: Doc, text: str, natural: int, exact: bool, budget: int) -> Built | None:
        rid = f"{fam}:{d.uid}#0"
        fill: dict[str, str] = {}
        if fam == "dialogue":
            fill = {"speaker": _speaker(text) or "", "topic": _topic(d.refs) or ""}
            for _ in range(4):  # the fill is read from the CUT text (v1); iterate until the instruction is stable
                cut = fit.cut(fam, text, _instruction(cfg, fam, rid, fill))
                new = {"speaker": _speaker(cut) or "", "topic": fill["topic"]}
                if new == fill:
                    break
                fill = new
        else:
            cut = fit.cut(fam, text, _instruction(cfg, fam, rid, {}))
        row = _make_row(fam, d.uid, d.source, cut, 0, fill, fit, cfg)
        if row is not None:
            used = len(cut)
            starts, pos = [], 0
            for p in d.parts:
                starts.append(pos)
                pos += len(p) + 2
            n_parts = sum(st < used for st in starts)
            row.meta = {"side": d.side, "natural_tokens": natural, "natural_exact": exact, "budget": budget,
                        "below_budget": exact and natural < budget, "parts_used": n_parts,
                        "shards": d.shards[:n_parts]}
        return row

    out: list[Built] = []
    eligible = 0
    for d in docs:
        if len(out) >= need:
            break
        budget = fit.pack_cap(fam, _instruction(cfg, fam, f"{fam}:{d.uid}#0"))
        thr = budget if min_context_tokens is None else min_context_tokens
        text = d.text()
        n, exact = natural_tokens(fit, text, max(thr, budget) + 256)
        info.append((d, text, n, budget, exact, thr))
        if n >= thr:
            eligible += 1
            row = row_of(d, text, n, exact, budget)
            if row is not None:
                out.append(row)
    n_long = len(out)
    if len(out) < need:   # fallback: the longest remaining documents
        taken = {r.id for r in out}
        rest = sorted((x for x in info if x[2] < x[5]), key=lambda x: (-x[2], x[0].index))
        for d, text, n, budget, exact, _thr in rest:
            if len(out) >= need:
                break
            if f"{fam}:{d.uid}#0" in taken:
                continue
            row = row_of(d, text, n, exact, budget)
            if row is not None:
                out.append(row)
    if len(out) < need:
        raise RuntimeError(f"self-study {fam} (long): only {len(out)} rows (need {need})")
    order = {f"{fam}:{d.uid}#0": d.index for d in docs}
    out.sort(key=lambda r: order[r.id])
    counts = {"candidates_scanned": len(info), "candidates_total": len(docs), "eligible_seen": eligible,
              "rows_at_or_above_min": n_long, "rows_fallback": len(out) - n_long,
              "rows_below_budget": sum(bool(r.meta["below_budget"]) for r in out),
              "sides": dict(Counter(r.meta["side"] for r in out))}
    if fam == "code":
        sh = Counter(s for r in out for s in r.meta["shards"])
        counts["files_used_by_shard_range"] = {"0-3 (v1)": sum(v for k, v in sh.items() if k < 4),
                                               "4+": sum(v for k, v in sh.items() if k >= 4)}
        counts["shards_used"] = len(sh)
    return out, counts


def build_rows(units: Mapping[str, list[dict[str, Any]]], fit: Fit, cfg: PromptSetConfig, *, n: int = N_ROWS,
               log: Callable[[str], None] = print, long_units: Mapping[str, list[dict[str, Any]]] | None = None,
               min_context_tokens: int | None = None, counts: dict[str, Any] | None = None, jobs: int | None = 1
               ) -> tuple[list[Built], dict[str, list[Built]]]:
    """(rows in file order, rows per family): ``n // 5`` per family, interleaved (row i = FAMILIES[i % 5]).
    ``long_units`` given: code / web / dialogue by :func:`long_family_rows` (``--select long``; their counts go to
    ``counts``), puzzle / chat from ``units`` as v1. The families are independent: built in ``jobs`` forked workers
    (same rows at any ``jobs``)."""
    from kvt.data.fastbuild import pmap

    per = n // len(FAMILIES)

    def one(fam: str) -> tuple[list[Built], dict[str, Any] | None, list[str], float]:
        """(rows, counts, rows skipped for special tokens, seconds) of one family (families are independent)."""
        t0, n_special = time.time(), len(fit.special)
        if long_units is not None and fam in LONG_FAMILIES:
            rows, c = long_family_rows(fam, long_units[fam], per, fit, cfg, min_context_tokens)
        else:
            src = {s: units[s] for s in PUZZLE_SOURCES} if fam == "puzzle" else units[fam]
            rows, c = family_rows(fam, src, per, fit, cfg), None
        return rows, c, fit.special[n_special:], time.time() - t0

    fam_rows = {}
    before = list(fit.special)
    got = pmap(one, FAMILIES, jobs, min_per_job=1)
    fit.special[:] = before + [x for _r, _c, special, _s in got for x in special]   # (workers' skips, family order)
    for fam, (rows_f, c, _special, secs) in zip(FAMILIES, got, strict=True):
        fam_rows[fam] = rows_f
        if c is not None and counts is not None:
            counts[fam] = c
        log(f"[selfstudy] {fam}: {len(rows_f)} rows ({secs:.0f}s)")
    pos: Counter[str] = Counter()
    rows = []
    for i in range(n):
        f = FAMILIES[i % len(FAMILIES)]
        rows.append(fam_rows[f][pos[f]])
        pos[f] += 1
    return rows, fam_rows


def encode_rows(rows: Sequence[Built]) -> bytes:
    """The contexts JSONL bytes (the v1 pin serialisation)."""
    return "".join(json.dumps(r.pin_row(), ensure_ascii=False) + "\n" for r in rows).encode("utf-8")


def stats(rows: Sequence[Built], fam_rows: Mapping[str, Sequence[Built]], n_heldout: int = N_HELDOUT
          ) -> dict[str, Any]:
    def q(xs: Sequence[int]) -> list[int]:
        s = sorted(xs)
        return [s[min(len(s) - 1, int(len(s) * f))] for f in (0.1, 0.5, 0.9)] + [s[-1]]

    return {f: {"rows": len(fam_rows[f]), "heldout": sum(r.family == f for r in rows[:n_heldout]),
                "sources": dict(Counter(r.source for r in fam_rows[f])),
                "templates": dict(Counter(r.template for r in fam_rows[f])),
                "prompt_tokens_p10_p50_p90_max": q([r.prompt_tokens for r in fam_rows[f]]),
                "context_tokens_p10_p50_p90_max": q([r.context_tokens for r in fam_rows[f]])} for f in FAMILIES}


# ------------------------------------------------------------------------------------------------- provenance + TOML
def provenance(base: PromptSetConfig, *, context_len: int, answers_cap: int, tokenizer: str, fingerprint: str,
               model: str, chat: str, units_sha: str, long: Mapping[str, Any] | None = None,
               length_rule: str = "budget", exclusion: Mapping[str, Any] | None = None,
               special: Sequence[str] = ()) -> dict[str, Any]:
    """The provenance block of a build: v1's rules with the length rules replaced (module doc); ``long`` =
    ``{units_sha, units_prov, min_context_tokens, counts}`` of a ``--select long`` build (its document rules,
    sources, minimum and counts); ``length_rule = "v1"``: v1's own rule counted in the receiver's tokenizer and chat
    head (:func:`v1_provenance`); ``exclusion`` = :func:`pool_exclusion`'s record (the pair's stage-1 pool documents
    left out by identity); ``special`` = the row ids skipped because their text encodes to special tokens."""
    if length_rule == "v1":
        return v1_provenance(base, context_len=context_len, answers_cap=answers_cap, tokenizer=tokenizer,
                             fingerprint=fingerprint, model=model, chat=chat, units_sha=units_sha,
                             exclusion=exclusion, special=special)
    b = context_len - answers_cap
    rules = dict(base.provenance.rules)
    rules.update(_exclusion_rules(exclusion, special))
    rules.update({
        "length": f"per row, the WHOLE prompt the receiver is fed (kvt.models.chat user_ids + tail_ids of model "
                  f"{model}, chat format {chat}: head for the row's mapped thinking flag + context + '\\n\\n' + "
                  f"instruction + the assistant-open tail, Qwen3 thinking-off incl. the empty think block) is <= "
                  f"context_len - answers_cap = {context_len} - {answers_cap} = {b:,} tokens of the receiver's "
                  "tokenizer (add_special_tokens=False)",
        "cut_rule": f"head_tokens against the row's budget: when the whole prompt exceeds {b:,}, decode the first "
                    "(budget - prompt tokens of an empty context) context tokens, cut at the last newline (else the "
                    f"last '. ') when it lies in the second half, right-strip, shrink by 5% until the whole prompt is "
                    f"<= {b:,} tokens",
        "code": "whole files of one repo ('# file: repo/path' header) joined by blank lines while the sum of their "
                "token counts <= the row's context budget (the first file always), then the cut rule; one row per "
                "repo",
        "dialogue": "meeting segments joined by blank lines while their token sum <= the chunk row's context budget "
                    f"(chunk j of a meeting starts after chunk j - 1), at most {DIALOGUE_ROUNDS} chunk rounds (first "
                    "chunks of every meeting, then second chunks, ...), then the cut rule (fill read from the cut "
                    "text, the cut redone until the instruction is stable)",
        "context_budget": f"a row's context budget = {b:,} - the whole-prompt tokens of an empty context with the "
                          "row's hash-picked template (fill values empty); it sizes packing and the first decode of "
                          "the cut, the whole-prompt check decides",
        "puzzle": "the problem text only (OpenThoughts math / biology / physics / chemistry / puzzle, "
                  "Knights-and-Knaves people3-8, FLD.v2), sources in rotation; never cut: a problem whose whole "
                  f"prompt exceeds {b:,} is skipped",
        "chat": "the AM-Qwen3 prompt prefix as drawn (seed 1, 6,000 rows; earlier assistant turns = final answers) "
                "minus its legacy Qwen3 user head, stored verbatim (not right-stripped); a prefix whose whole prompt "
                f"exceeds {b:,} tokens was skipped whole",
        "units": f"the self-study side kept units of pin {UNITS_PIN} (sha256 {units_sha[:12]}...), unit order as "
                 "stored",
    })
    derived = {"builder": "kvt/data/selfstudy_build.py (python -m kvt.data.selfstudy_build build)",
               "units_pin": UNITS_PIN, "units_sha256": units_sha,
               "templates": f"configs/prompts/{TEMPLATE_SET}.toml", "model": model,
               **_exclusion_derived(exclusion)}
    rules["select"] = ("natural: v1's packing (code files / meeting segments up to the row's context budget, at "
                       "most 8 dialogue chunk rounds), every family from the v1 units")
    if long is not None:
        m = long["min_context_tokens"]
        up = long["units_prov"]
        mtxt = "the row's context budget" if m is None else f"{m:,} tokens"
        doc = (f"ONE whole document per row, row id <family>:<unit>#0, eligible when its natural (uncut) length "
               f">= the minimum ({mtxt}), taken in candidate order; then the cut rule")
        rules.update({
            "select": "long: code / web / dialogue rows are whole naturally long documents (no packing of unrelated "
                      "units, no chunk rounds) from the long units pin; puzzle / chat rows exactly v1's (v1 units, "
                      "v1 rule under this length budget)",
            "min_context_tokens": f"{mtxt} (--min-context-tokens{'' if m is None else ' ' + str(m)}): the minimum "
                                  "natural length (receiver tokens of the whole joined document) a code / web / "
                                  "dialogue document needs to be selected; when a family cannot reach 276 rows that "
                                  "way, the longest remaining candidates (ties: candidate order) fill it up and are "
                                  "counted as rows_fallback / rows_below_budget",
            "code": "one repo's files in path order ('# file: repo/path' header, v1's text), joined by blank lines; "
                    + doc,
            "web": "one FineWeb-long document (pool rows250k-2250k, sha256 a3eac51c..., EVERY doc of the pool as a "
                   "candidate, hash order, the 232 stage-1 base docs excluded); " + doc,
            "dialogue": "one MeetingBank meeting's segments in csv order joined by blank lines; " + doc
                        + " (fill read from the cut text, the cut redone until the instruction is stable; topic from "
                          "the meeting's segment references)",
            "row_order": "within a family, rows in candidate (hash) order; families interleaved as v1",
            "sources": json.dumps({"code_shards": up["code_shards"], "sides": up["sides"],
                                   "units_per_family_side": up["per_key_side"]}, sort_keys=True),
            "decontam_long_units": json.dumps(up["decontam"], sort_keys=True),
            "counts": json.dumps(long["counts"], sort_keys=True),
            "disjoint": "long units are on the self-study / stream sides (never the pool side) and were checked "
                        "against every unit of the stage-1 pool pins " + ", ".join(up["pool_pins"]),
        })
        derived.update({"long_units_pin": LONG_UNITS_PIN, "long_units_sha256": long["units_sha"]})
    return {"context_cap": b, "max_prompt": b, "context_len": context_len, "answers_cap": answers_cap,
            "count_tokenizer": {"cut": tokenizer, "pack": tokenizer, "fingerprint": fingerprint},
            "derived_from": derived, "rules": dict(sorted(rules.items()))}


def _exclusion_rules(exclusion: Mapping[str, Any] | None, special: Sequence[str]) -> dict[str, str]:
    """The [provenance.rules] entries of the identity exclusion and the special-token skip (none when absent)."""
    out = {}
    if exclusion is not None:
        out["stage1_exclusion"] = (
            f"the documents of the pair's stage-1 pool pin {exclusion['pool_pin']} (sha256 "
            f"{exclusion['pool_sha256'][:12]}..., units pin {exclusion['units_pin']}) are excluded BY IDENTITY: every "
            "self-study unit whose uid is a part of a pool row, or whose group (repo / meeting / unit) is the group of "
            f"one ({exclusion['parts']:,} parts, {exclusion['groups']:,} groups; {exclusion['excluded']} self-study "
            "units excluded: the generic-v1 side split already keeps the pool side apart); no re-tokenizing or "
            "re-counting of stage 1 (lily-merge 2026-10-23, user D19; the old web_excluded_rows rule, counted in one "
            "fixed tokenizer, is not applied by this build)")
    if exclusion is not None or special:
        out["special_tokens"] = ("a row whose context or instruction encodes to special tokens of the receiver's "
                                 "tokenizer (kvt.models.chat.plain_problems: turn markers come from the chat format "
                                 f"only) is not built, the next unit is taken: {len(special)} skipped"
                                 + (f" ({', '.join(special[:8])}{', ...' if len(special) > 8 else ''})"
                                    if special else ""))
    return out


def _exclusion_derived(exclusion: Mapping[str, Any] | None) -> dict[str, str]:
    if exclusion is None:
        return {}
    return {"pool_pin": str(exclusion["pool_pin"]), "pool_sha256": str(exclusion["pool_sha256"])}


def v1_provenance(base: PromptSetConfig, *, context_len: int, answers_cap: int, tokenizer: str, fingerprint: str,
                  model: str, chat: str, units_sha: str, exclusion: Mapping[str, Any] | None,
                  special: Sequence[str]) -> dict[str, Any]:
    """The provenance of a ``--length-rule v1`` build: v1's rules verbatim except that every count is the receiver's
    (tokenizer + chat head) and the stage-1 documents are excluded by identity (D19)."""
    rules = dict(base.provenance.rules)
    rules.update(_exclusion_rules(exclusion, special))
    rules.update({
        "length": f"generic-selfstudy-v1's length rule with every count in receiver {model}'s own tokenizer "
                  f"(add_special_tokens=False): code / dialogue / web contexts cut to <= {V1_CONTEXT_CAP:,} tokens "
                  f"(cut_rule), the user turn ({model}'s chat head of format {chat} for the row's mapped thinking flag "
                  "+ context + '\\n\\n' + instruction; kvt.models.chat.user_ids) <= "
                  f"{V1_MAX_PROMPT:,} tokens (rows over it are not built), a chat prefix whose user turn exceeds "
                  f"{V1_CONTEXT_CAP:,} tokens skipped whole; the assistant-open tail is not counted (v1: the same "
                  "rule counted with the tokenizers and head recorded in generic-selfstudy-v1's provenance)",
        "code": f"whole files of one repo ('# file: repo/path' header) joined by blank lines while the sum of their "
                f"{model} token counts <= {V1_CONTEXT_CAP:,} (the first file always), then the cut rule; one row per "
                "repo",
        "dialogue": f"meeting segments joined by blank lines while their {model} token sum <= {V1_CONTEXT_CAP:,}, at "
                    f"most {DIALOGUE_ROUNDS} chunk rounds (first chunks of every meeting, then second chunks, ...), "
                    "then the cut rule (fill read from the cut text)",
        "min_context": f"code 512, dialogue 1024, web 1024, puzzle 1, chat 1 {model} tokens (shorter units skipped)",
        "web": "the head of one FineWeb-long document (rows250k-2250k, sha256 a3eac51c...): the self-study side web "
               f"candidates of the units pin {UNITS_PIN} in its order (its 3,000 hash-ordered candidates were drawn "
               "by the legacy builder, which left out the 232 docs of the old FineWeb 32k base: a frozen, tokenizer-"
               "free input; nothing is counted for it at build time)",
        "units": f"the self-study side kept units of pin {UNITS_PIN} (sha256 {units_sha[:12]}...), unit order as "
                 "stored",
        "select": "natural: v1's packing (code files / meeting segments up to the context cap, at most 8 dialogue "
                  "chunk rounds), every family from the v1 units",
    })
    derived = {"builder": "kvt/data/selfstudy_build.py (python -m kvt.data.selfstudy_build build --length-rule v1)",
               "units_pin": UNITS_PIN, "units_sha256": units_sha,
               "templates": f"configs/prompts/{TEMPLATE_SET}.toml", "model": model, "length_rule": "v1",
               **_exclusion_derived(exclusion)}
    return {"context_cap": V1_CONTEXT_CAP, "max_prompt": V1_MAX_PROMPT, "context_len": context_len,
            "answers_cap": answers_cap,
            "count_tokenizer": {"cut": tokenizer, "pack": tokenizer, "fingerprint": fingerprint},
            "derived_from": derived, "rules": dict(sorted(rules.items()))}


def pool_exclusion(pool_pin: str) -> dict[str, Any]:
    """The documents of stage-1 pool pin ``pool_pin`` by identity (D19): every unit uid that is a part of one of its
    rows, and the groups (repo / meeting / unit) of those units, read from the pool's units pin (named in its
    manifest). Nothing is tokenized."""
    man, sha, rows = read_pin(pool_pin)
    parts = {str(p) for r in rows for p in r["parts"]}
    units_pin = str(man["provenance"]["units"]["pin"])
    _m, _s, urows = read_pin(units_pin)
    group = {str(u["uid"]): str(u.get("group", u["uid"])) for u in urows}
    mc = man["provenance"].get("multichat_build")       # a pool with the multichat family (generic-mix-v3)
    if mc is not None:
        from kvt.data.sources import read_pin_shared

        _m, _s, mrows = read_pin_shared(str(mc["units"]["pin"]))
        group.update({str(u["uid"]): str(u["group"]) for u in mrows})
    missing = sorted(p for p in parts if p not in group)
    if missing:
        raise ValueError(f"pool pin {pool_pin}: {len(missing)} parts are not units of {units_pin} ({missing[:3]})")
    groups = {group[p] for p in parts}
    return {"pool_pin": pool_pin, "pool_sha256": sha, "units_pin": units_pin, "uids": parts, "group_set": groups,
            "parts": len(parts), "groups": len(groups)}


def exclude_units(units: Mapping[str, list[dict[str, Any]]], exclusion: dict[str, Any]
                  ) -> dict[str, list[dict[str, Any]]]:
    """``units`` minus every unit whose uid or group is in ``exclusion`` (:func:`pool_exclusion`); adds the count to
    ``exclusion["excluded"]`` (per source key: ``exclusion["excluded_by_key"]``)."""
    uids, groups = exclusion["uids"], exclusion["group_set"]
    out: dict[str, list[dict[str, Any]]] = {}
    by_key: Counter[str] = Counter(exclusion.get("excluded_by_key", {}))
    for key, us in units.items():
        keep = [u for u in us if u["uid"] not in uids and u.get("group", u["uid"]) not in groups]
        by_key[key] += len(us) - len(keep)
        out[key] = keep
    exclusion["excluded_by_key"] = {k: v for k, v in sorted(by_key.items()) if v}
    exclusion["excluded"] = sum(by_key.values())
    return out


def _toml_value(v: Any) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    if isinstance(v, str):
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, Mapping):
        return "{ " + ", ".join(f"{json.dumps(k) if not re.fullmatch(r'[A-Za-z0-9_-]+', k) else k} = "
                                f"{_toml_value(x)}" for k, x in v.items()) + " }"
    raise TypeError(type(v))


def config_toml(name: str, prov: Mapping[str, Any], *, model: str, context_len: int, answers_cap: int,
                select: str = "natural", min_context_tokens: int | None = None, root: Path | None = None,
                length_rule: str | None = None, pool_pin: str | None = None) -> str:
    """``configs/prompts/<name>.toml``: the families / templates / assign / assemble block of TEMPLATE_SET's TOML
    verbatim, this build's contexts pin and provenance."""
    src = ((root or paths.configs_dir()) / "prompts" / f"{TEMPLATE_SET}.toml").read_text()
    i, j = src.index("# Row r of family f gets template"), src.index("# How the contexts were BUILT")
    body = src[i:j].rstrip() + "\n"
    cmd = build_command(model, context_len, answers_cap, name, select=select, min_context_tokens=min_context_tokens,
                        length_rule=length_rule, pool_pin=pool_pin)
    budget = (f"every row's whole prompt (receiver {model}'s chat head + context + instruction + assistant-open "
              f"tail) is <= context_len - answers_cap = {context_len} - {answers_cap} tokens of {model}'s own "
              "tokenizer (v1: contexts cut to 7,500 Qwen3-8B tokens)")
    if select == "long":
        mtxt = "the row's context budget" if min_context_tokens is None else f"{min_context_tokens:,} tokens"
        what = (f"{name}: generic-selfstudy-v1's families, templates + assignment, 1,380 rows (276 per family, "
                f"interleaved, first 100 held out) and row-id scheme, with LONG contexts: {budget}. Code / web / "
                f"dialogue rows are whole naturally long documents (one repo / FineWeb doc / meeting of natural "
                f"length >= {mtxt}, widened candidate sources: see [provenance.rules]); puzzle / chat rows are v1's.")
    elif length_rule == "v1":
        what = (f"{name}: generic-selfstudy-v1's build rule with every token count in receiver {model}'s OWN "
                f"tokenizer and chat head (v1: the counts recorded in its own provenance): contexts <= "
                f"{V1_CONTEXT_CAP:,} tokens, user turn <= {V1_MAX_PROMPT:,} tokens; the documents of the pair's "
                f"stage-1 pool pin {pool_pin} excluded by identity (D19). Same units (pinned sources, side split, "
                "decontamination, order), templates + assignment, families, 1,380 rows (276 per family, interleaved, "
                "first 100 held out), row-id scheme (lily-merge 2026-10-23, decision 4).")
    else:
        what = (f"{name}: generic-selfstudy-v1 with ONE change, the length rule: {budget}. Same units (pinned "
                "sources, side split, decontamination, order), templates + assignment, families, 1,380 rows (276 per "
                "family, interleaved, first 100 held out), row-id scheme.")
    what += (f" Built by {cmd} (kvt/data/selfstudy_build.py; its check-v1 reproduces the v1 pin byte for byte with "
             "v1's length rule).")
    head = (textwrap.fill(what, width=118, initial_indent="# ", subsequent_indent="# ", break_on_hyphens=False)
            + f'\n\ncontexts = {{ pin = "{name}", file = "contexts.jsonl" }}\n\n')
    return head + body + "\n" + _prov_lines(prov)


def _prov_lines(prov: Mapping[str, Any]) -> str:
    p = dict(prov)
    lines = ["# How the contexts were BUILT (recorded provenance; the pin manifest's provenance block must match).",
             "[provenance]"]
    for k in ("context_cap", "max_prompt", "context_len", "answers_cap", "count_tokenizer", "derived_from"):
        lines.append(f"{k} = {_toml_value(p[k])}")
    lines += ["", "[provenance.rules]"]
    lines += [f"{k} = {_toml_value(v)}" for k, v in p["rules"].items()]
    return "\n".join(lines) + "\n"


# ------------------------------------------------------------------------------------------------- pins
def _write_pin(pin: str, payload: bytes, file: str, prov: Mapping[str, Any], source: str,
               extra: Mapping[str, Any] | None = None) -> Path:
    base = paths.hot(paths.data_rel(pin))
    write_bytes_atomic(base / file, payload)
    write_json_atomic(base / "MANIFEST.json", {
        "pin": pin, "files": [{"path": file, "size": len(payload), "sha256": sha256_bytes(payload)}],
        "source": source, "provenance": dict(prov), "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **dict(extra or {})})
    return base


def pin_units(export_dir: Path) -> Path:
    """Pin the exported self-study side units (``units.jsonl`` + ``export.json`` of
    ``scripts/selfstudy_units_export.py``) as ``data/generic-selfstudy-units-v1/`` on hot disk."""
    payload = bytes(read_bytes(export_dir / "units.jsonl"))
    meta = read_json(export_dir / "export.json")
    assert isinstance(meta, dict)
    if sha256_bytes(payload) != meta["units_sha256"] or not meta["old_build_equals_v1"]:
        raise ValueError(f"{export_dir}: units sha differs from export.json, or the legacy rebuild != v1")
    if meta.get("drops_equal_pool_units_pin") is False:
        raise ValueError(f"{export_dir}: the decontamination differs from the pool units pin's record")
    prov = {**meta["params"],
            "side": "selfstudy: sha256('generic-v1\\0side\\0' + group)[:8] % 10 == 1 (group = repo / meeting / unit "
                    "id)",
            "order": "per source: sha256('generic-v1\\0order\\0' + uid) order (code: repos in that order of the repo "
                     "name, a repo's files contiguous in path order); web: the first 3000 candidates",
            "fields": "code {text, path, license}; dialogue {segments: [{text, reference}]}; web {text}; puzzle "
                      "{problem}; chat {prefix} (+ key, family, source, uid, group)",
            **{k: meta[k] for k in ("web_excluded_rows", "decontam", "per_key")},
            "dropped_units": len(meta["dropped"]), "decontam_equals_pool_units_pin": meta["drops_equal_pool_units_pin"],
            "rebuilt_v1_sha256": meta["old_build_sha256"]}
    return _write_pin(UNITS_PIN, payload, "units.jsonl", prov,
                      "kvt.generic_data v1 (fetch + scan + the self-study side) of the legacy tree, exported by "
                      "scripts/selfstudy_units_export.py")


def pin_long_units(export_dir: Path) -> Path:
    """Pin the widened code / web / dialogue candidate units (``units.jsonl`` + ``export.json`` of
    ``scripts/selfstudy_long_units_export.py``) as ``data/generic-selfstudy-long-units-v1/`` on hot disk."""
    payload = bytes(read_bytes(export_dir / "units.jsonl"))
    meta = read_json(export_dir / "export.json")
    assert isinstance(meta, dict)
    if sha256_bytes(payload) != meta["units_sha256"]:
        raise ValueError(f"{export_dir}: units sha differs from export.json")
    prov = {**meta["params"],
            "sides": "selfstudy + stream: sha256('generic-v1\\0side\\0' + group)[:8] % 10 in 1..9 (never 0 = the "
                     "pool side of the stage-1 generic-mix pools)",
            "order": "per source: sha256('generic-v1\\0order\\0' + uid) order (code: repos in that order of the "
                     "repo name, a repo's files contiguous in path order)",
            "fields": "code {text, path, license, shard}; web {text}; dialogue {segments: [{text, reference}]} (+ key, "
                      "family, source, uid, group, side)",
            "code_shards": meta["code_shards"], "per_key_side": meta["per_key_side"], "decontam": meta["decontam"],
            "dropped_units": len(meta["dropped"]), "decontam_changed_vs_v1_scan": meta["drops_changed_vs_v1_scan"],
            "web_excluded_rows": meta["web_excluded_rows"], "pool_pins": meta["pool_pins_checked"],
            "pool_parts_checked": meta["pool_parts_checked"]}
    return _write_pin(LONG_UNITS_PIN, payload, "units.jsonl", prov,
                      "kvt.generic_data v1 with widened code shards / web candidates (fetch + scan + the self-study "
                      "and stream sides) of the legacy tree, exported by scripts/selfstudy_long_units_export.py")


def _tokenizer(model: str, cache_dir: Path | None) -> tuple[Any, Any, str]:
    from kvt.config.load import load_model
    from kvt.models.registry import load_tokenizer, tokenizer_fingerprint

    spec = load_model(model)
    tok = load_tokenizer(spec, cache_dir=cache_dir)
    return spec, tok, tokenizer_fingerprint(tok)


def check_base_tokenizer(base: PromptSetConfig, spec: Any, fp: str) -> None:
    """The ``--add-family`` builders keep ``base``'s rows (cut and packed in ITS count tokenizer) verbatim: refuse a
    receiver ``spec`` (tokenizer fingerprint ``fp``) whose tokenizer is not the one ``base`` was counted with (its
    ``provenance.count_tokenizer`` pins, by pin or by their models' recorded fingerprints in
    ``configs/data_tokenizers.toml``), e.g. a Gemma receiver on generic-selfstudy-v1's Qwen-counted rows."""
    from kvt.config.load import load_models
    from kvt.config.validate import TOKENIZER_PIN, data_tokenizers

    ct = base.provenance.count_tokenizer
    pins = {v for k, v in ct.items() if k != "fingerprint" and TOKENIZER_PIN.match(v)}
    recorded = data_tokenizers().get("fingerprints", {})
    want = {ct["fingerprint"]} if "fingerprint" in ct else set()
    want |= {str(recorded[m.name]) for m in load_models().values()
             if f"{m.tokenizer_id}@{m.tokenizer_revision}" in pins and m.name in recorded}
    if f"{spec.tokenizer_id}@{spec.tokenizer_revision}" in pins or fp in want:
        return
    raise ValueError(f"--add-family: the base set {base.name} was counted with {sorted(pins) or sorted(want)}, not "
                     f"receiver {spec.name}'s tokenizer (fingerprint {fp}); its rows are not this receiver's (build the "
                     "receiver's own base set first)")


def long_stats(fam_rows: Mapping[str, Sequence[Built]]) -> dict[str, Any]:
    """Rows of each family at or above 16k / 30k whole-prompt tokens."""
    return {f: {"rows_ge_16k": sum(r.prompt_tokens >= 16_384 for r in rs),
                "rows_ge_30k": sum(r.prompt_tokens >= 30_000 for r in rs)} for f, rs in fam_rows.items()}


def build_command(model: str, context_len: int, answers_cap: int, pin: str, *, select: str = "natural",
                  min_context_tokens: int | None = None, length_rule: str | None = None,
                  pool_pin: str | None = None) -> str:
    """The CLI line that builds ``pin`` (recorded in its manifest and TOML)."""
    return (f"python -m kvt.data.selfstudy_build build --model {model} --context-len {context_len} --answers-cap "
            f"{answers_cap}" + (f" --length-rule {length_rule}" if length_rule else "") + f" --select {select}"
            + ("" if min_context_tokens is None else f" --min-context-tokens {min_context_tokens}")
            + (f" --pool-pin {pool_pin}" if pool_pin else "") + f" --out-pin {pin}")


def build(model: str, context_len: int, answers_cap: int, pin: str, *, length_rule: str, pool_pin: str,
          select: str = "natural", min_context_tokens: int | None = None, cache_dir: Path | None = None,
          config_out: Path | None = None, log: Callable[[str], None] = print, jobs: int | None = None
          ) -> dict[str, Any]:
    """Build prompt-set pin ``pin`` for receiver ``model`` and write it (+ the TOML at ``config_out``).
    ``length_rule``: ``v1`` (:class:`LegacyV1Fit` in the receiver's tokenizer + chat head; needs ``context_len -
    answers_cap`` = 8,192 and the natural selection) or ``budget`` (:class:`BudgetFit` at (L, A)). ``pool_pin`` = the
    pair's stage-1 pool pin: its documents are excluded by identity (:func:`pool_exclusion`, D19). ``select``:
    ``natural`` (v1's packing over the v1 units) or ``long`` (whole naturally long code / web / dialogue documents of
    the long units pin with natural length >= ``min_context_tokens``, default the row's context budget; puzzle / chat
    as v1)."""
    from kvt.config.load import load_prompts
    from kvt.models.chat import for_spec
    from kvt.models.thinking import prompt_row_thinking

    if select not in ("natural", "long"):
        raise ValueError(f"select must be natural | long, got {select!r}")
    if min_context_tokens is not None and select != "long":
        raise ValueError("--min-context-tokens applies to --select long only")
    if length_rule not in ("v1", "budget"):
        raise ValueError(f"length_rule must be v1 | budget, got {length_rule!r}")
    if length_rule == "v1" and (select != "natural" or context_len - answers_cap != V1_MAX_PROMPT):
        raise ValueError(f"--length-rule v1 is v1's natural selection with context_len - answers_cap = "
                         f"{V1_MAX_PROMPT} (got --select {select}, {context_len} - {answers_cap})")
    t0 = time.time()
    cfg = load_prompts(TEMPLATE_SET)
    spec, tok, fp = _tokenizer(model, cache_dir)
    fmt = for_spec(spec)
    thinking = {f: prompt_row_thinking(cfg.families[f].thinking, spec, None, None) for f in FAMILIES}
    units_sha, units = read_units()
    exclusion = pool_exclusion(pool_pin)
    units = exclude_units(units, exclusion)
    log(f"[selfstudy] stage-1 pool {pool_pin}: {exclusion['parts']} parts, {exclusion['excluded']} self-study units "
        "excluded by identity")
    fit: Fit = (LegacyV1Fit(tok, lambda f: fmt.head_for(thinking[f])) if length_rule == "v1"
                else BudgetFit(tok, fmt, thinking, context_len, answers_cap))
    long = None
    counts: dict[str, Any] = {}
    if select == "long":
        long_man, long_sha, long_rows = read_pin(LONG_UNITS_PIN)
        long_units: dict[str, list[dict[str, Any]]] = {}
        for r in long_rows:
            long_units.setdefault(r["key"], []).append(r)
        long_units = exclude_units(long_units, exclusion)
        rows, fam_rows = build_rows(units, fit, cfg, log=log, long_units=long_units,
                                    min_context_tokens=min_context_tokens, counts=counts, jobs=jobs)
        for f, c in long_stats(fam_rows).items():
            counts.setdefault(f, {}).update(c)
        long = {"units_sha": long_sha, "units_prov": long_man["provenance"],
                "min_context_tokens": min_context_tokens, "counts": counts}
    else:
        rows, fam_rows = build_rows(units, fit, cfg, log=log, jobs=jobs)
    payload = encode_rows(rows)
    excl_rec = {k: v for k, v in exclusion.items() if k not in ("uids", "group_set")}
    prov = provenance(cfg, context_len=context_len, answers_cap=answers_cap,
                      tokenizer=f"{spec.tokenizer_id}@{spec.tokenizer_revision}", fingerprint=fp, model=spec.name,
                      chat=spec.chat, units_sha=units_sha, long=long, length_rule=length_rule, exclusion=excl_rec,
                      special=fit.special)
    st = stats(rows, fam_rows)
    if max(r.prompt_tokens for r in rows) > context_len - answers_cap:
        raise AssertionError("a row's whole prompt exceeds context_len - answers_cap")
    cmd = build_command(model, context_len, answers_cap, pin, select=select, min_context_tokens=min_context_tokens,
                        length_rule=length_rule, pool_pin=pool_pin)
    _write_pin(pin, payload, "contexts.jsonl", prov, cmd,
               {"stats": {"rows": len(rows), "heldout": N_HELDOUT, "thinking": thinking, "per_family": st,
                          "long": counts, "stage1_exclusion": excl_rec, "skipped_special": list(fit.special),
                          "built_seconds": round(time.time() - t0)}})
    if config_out is not None:
        config_out.write_text(config_toml(pin, prov, model=spec.name, context_len=context_len,
                                          answers_cap=answers_cap, select=select,
                                          min_context_tokens=min_context_tokens, length_rule=length_rule,
                                          pool_pin=pool_pin))
    return {"pin": pin, "sha256": sha256_bytes(payload), "rows": len(rows), "per_family": st, "long": counts,
            "stage1_exclusion": excl_rec, "skipped_special": list(fit.special), "seconds": round(time.time() - t0)}


def check_v1(cache_dir: Path | None = None, log: Callable[[str], None] = print, jobs: int | None = None
             ) -> dict[str, Any]:
    """LEGACY v1 REPRODUCTION PROOF ONLY (never a build path for a pair): build with v1's length rule in v1's own
    counting tokenizer (Qwen3-8B, the tokenizer generic-selfstudy-v1 was cut with) and compare with the
    generic-selfstudy-v1 pin byte for byte. Every real build names its receiver (``build --model``)."""
    from kvt.config.load import load_prompts

    cfg = load_prompts(TEMPLATE_SET)
    _spec, tok, _fp = _tokenizer("qwen3-8b", cache_dir)
    _units_sha, units = read_units()
    rows, _ = build_rows(units, LegacyV1Fit(tok), cfg, log=log, jobs=jobs)
    payload = encode_rows(rows)
    _man, v1_sha, v1_rows = read_pin(cfg.contexts.pin, cfg.contexts.file)
    diff = [r.id for r, o in zip(rows, v1_rows, strict=True) if r.pin_row() != o]
    return {"sha256": sha256_bytes(payload), "v1_sha256": v1_sha, "equal": sha256_bytes(payload) == v1_sha,
            "rows_differing": len(diff), "first_differing": diff[:5]}


# ------------------------------------------------------------------------------------------------- added family
RETR_FAMILY = "retrieval"
RETR_SALT = "generic-retr-v1"
RETR_MIN_HAY = 200            # haystack tokens at least (a target too small for the records is raised to fit them)
RETR_LOG2_LO = 10.0           # targets: 2 ** U(10, log2(L - A)) whole-prompt tokens
RETR_EXCLUDE_PINS = (TEMPLATE_SET, "generic-selfstudy-L32k-qwen3-v1")   # their web rows' docs are never haystacks
FAMILIES6 = (*FAMILIES, RETR_FAMILY)


def _hs(salt: str, *parts: str) -> str:
    return hashlib.sha256("\0".join((salt, *parts)).encode()).hexdigest()


def retrieval_rows(web_units: Sequence[Mapping[str, Any]], exclude: set[str], n: int, fit: BudgetFit, salt: str,
                   log: Callable[[str], None] = print) -> tuple[list[Built], list[dict[str, Any]]]:
    """``n`` rows of the retrieval family (module doc of :mod:`kvt.data.retrieval_gen`) and their sidecar records.

    Row k: ``rng = Random(sha256(salt \0 row \0 k))``; target whole-prompt length ``round(2 ** U(10, log2(L - A)))``
    (first draw); subtype ``SUBTYPES[k % 4]``; facts + positions from the same rng. Haystacks: the FineWeb-long docs of
    ``web_units`` not in ``exclude``, in ``sha256(salt \0 haystack \0 uid)`` order; rows take docs in decreasing
    target order (ties: k), each the first unused doc whose natural length covers its haystack need. The doc head is
    cut by the head_tokens rule so the whole prompt (records inserted, question) is <= the target, then the records
    are inserted at paragraph / sentence boundaries. Rows are returned in k order."""
    import math
    import random

    from kvt.data import retrieval_gen as RG

    lo, hi = RETR_LOG2_LO, math.log2(fit.budget)
    plans = []
    for k in range(n):
        rng = random.Random(int(_hs(salt, "row", str(k)), 16))
        target = min(fit.budget, int(round(2 ** (lo + (hi - lo) * rng.random()))))
        facts = RG.make_facts(RG.SUBTYPES[k % len(RG.SUBTYPES)], rng)
        fr = RG.fractions(rng, len(facts.records), facts.ordered)
        over = fit.prompt_tokens(RETR_FAMILY, "", facts.question)
        rec_tok = fit.count("\n".join(facts.records)) + 2 * len(facts.records)
        need = target - over - rec_tok
        raised = need < RETR_MIN_HAY
        if raised:
            need, target = RETR_MIN_HAY, over + rec_tok + RETR_MIN_HAY
        plans.append({"k": k, "target": target, "raised": raised, "facts": facts, "fracs": fr, "need": need})
    cands = sorted((u for u in web_units if u["uid"] not in exclude), key=lambda u: _hs(salt, "haystack", u["uid"]))
    known: dict[str, tuple[int, bool]] = {}
    used: set[str] = set()
    doc_of: dict[int, Mapping[str, Any]] = {}
    for pl in sorted(plans, key=lambda p: (-p["target"], p["k"])):
        want = pl["need"] + 64
        for u in cands:
            if u["uid"] in used:
                continue
            got = known.get(u["uid"])
            if got is None or (not got[1] and got[0] < want):
                got = known[u["uid"]] = natural_tokens(fit, u["text"], want)
            if got[0] >= want:
                used.add(u["uid"])
                doc_of[pl["k"]] = u
                break
        else:
            raise RuntimeError(f"retrieval row {pl['k']}: no unused haystack reaches {want} tokens")
    from kvt.data.fastbuild import pmap

    def row_of(pl: dict[str, Any]) -> tuple[Built, dict[str, Any]]:
        """The row of plan ``pl`` on its haystack (rows are independent: cut in forked workers)."""
        u, f = doc_of[pl["k"]], pl["facts"]

        def fits(c: str) -> bool:
            return fit.prompt_tokens(RETR_FAMILY, RG.insert_records(c.rstrip(), f.records, pl["fracs"])[0],
                                     f.question) <= pl["target"]

        cut = head_cut(fit.tok, u["text"], pl["need"], fits)
        context, offs = RG.insert_records(cut.rstrip(), f.records, pl["fracs"])
        context = context.rstrip()
        if any(context.count(r) != 1 for r in f.records):
            raise AssertionError(f"retrieval row {pl['k']}: a record is missing or repeated in its context")
        rid = f"{RETR_FAMILY}:{u['uid']}#0"
        n_prompt = fit.prompt_tokens(RETR_FAMILY, context, f.question)
        return (Built(rid, RETR_FAMILY, "fineweb+synthetic", "question", context, {"question": f.question},
                      n_prompt, fit.count(context), {"subtype": f.subtype, "target": pl["target"], "side": u["side"]}),
                {"id": rid, "k": pl["k"], "subtype": f.subtype, "target_tokens": pl["target"],
                 "target_raised": pl["raised"], "prompt_tokens": n_prompt,
                 "haystack": {"uid": u["uid"], "side": u["side"]},
                 "records": [{"text": r, "offset": o} for r, o in zip(f.records, offs, strict=True)],
                 "question": f.question, "answer": f.answer, "detail": f.detail})

    got = pmap(row_of, plans)
    rows, side = [r for r, _s in got], [s for _r, s in got]
    log(f"[selfstudy] retrieval: {len(rows)} rows, {len(known)} haystack candidates measured")
    return rows, side


def _q(xs: Sequence[int]) -> list[int]:
    s = sorted(xs)
    return [s[min(len(s) - 1, int(len(s) * f))] for f in (0.1, 0.5, 0.9)] + [s[-1]]


def retrieval_counts(side: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    from kvt.data import retrieval_gen as RG

    out: dict[str, Any] = {}
    for st in RG.SUBTYPES:
        rs = [r for r in side if r["subtype"] == st]
        out[st] = {"rows": len(rs), "target_p10_p50_p90_max": _q([r["target_tokens"] for r in rs]),
                   "prompt_p10_p50_p90_max": _q([r["prompt_tokens"] for r in rs]),
                   "targets_raised": sum(r["target_raised"] for r in rs),
                   "records_p50_max": [_q([len(r["records"]) for r in rs])[1], max(len(r["records"]) for r in rs)]}
    out["kv"]["two_key_questions"] = sum(r["subtype"] == "kv" and ", " in r["answer"] for r in side)
    out["kv"]["value_formats"] = dict(Counter(r["detail"]["format"] for r in side if r["subtype"] == "kv"))
    out["multihop"]["hops"] = dict(sorted(Counter(r["detail"]["hops"] for r in side if r["subtype"] == "multihop")
                                          .items()))
    out["ordinal"]["fields"] = dict(Counter(r["detail"]["field"] for r in side if r["subtype"] == "ordinal"))
    out["aggregate"]["modes"] = dict(Counter(r["detail"]["mode"] for r in side if r["subtype"] == "aggregate"))
    out["haystack_sides"] = dict(Counter(r["haystack"]["side"] for r in side))
    lens = [r["prompt_tokens"] for r in side]
    out["prompt_tokens_by_octave"] = {f"{2 ** e}-{2 ** (e + 1)}": sum(2 ** e <= x < 2 ** (e + 1) for x in lens)
                                      for e in range(9, 15)}
    ratio = sorted(r["prompt_tokens"] / r["target_tokens"] for r in side)
    out["achieved_over_target_p10_p50_min"] = [round(ratio[len(ratio) // 10], 3), round(ratio[len(ratio) // 2], 3),
                                               round(ratio[0], 3)]
    return out


def config_toml_added(name: str, prov: Mapping[str, Any], *, model: str, context_len: int, answers_cap: int,
                      n_add: int, salt: str, root: Path | None = None) -> str:
    """``configs/prompts/<name>.toml`` of a v1 + retrieval set: v1's families / templates / assign / assemble verbatim
    plus the retrieval family (one template ``{question}``: each row's question is its fill), and the provenance."""
    src = ((root or paths.configs_dir()) / "prompts" / f"{TEMPLATE_SET}.toml").read_text()
    i, j = src.index("# Row r of family f gets template"), src.index("# How the contexts were BUILT")
    body = src[i:j].rstrip() + "\n"
    cmd = (f"python -m kvt.data.selfstudy_build build --model {model} --context-len {context_len} --answers-cap "
           f"{answers_cap} --length-rule budget --add-family retrieval --retr-rows {n_add} --retr-salt {salt} "
           f"--out-pin {name}")
    what = (f"{name}: generic-selfstudy-v1's 1,380 rows verbatim (same ids, contexts, instructions) plus a 6th family "
            f"'retrieval' of {n_add} rows: one FineWeb-long haystack per row with synthetic records inserted (key -> "
            "high-entropy value lookups with look-alike keys, multi-hop reference chains, ordinal near-duplicate "
            "records, aggregation / counting) and a question about them, in our own phrasings (no RULER template, "
            "see [provenance.rules] retrieval_*). Each retrieval row's whole prompt (receiver "
            f"{model}'s chat head + context + question + assistant-open tail) hits a target drawn log2-uniform in "
            f"[1024, {context_len} - {answers_cap}] tokens of {model}'s tokenizer. Rows: row i = (code, dialogue, "
            "web, puzzle, chat, retrieval)[i % 6], the first 120 rows (20 per family) held out. Built by " + cmd
            + " (kvt/data/selfstudy_build.py + kvt/data/retrieval_gen.py).")
    head = (textwrap.fill(what, width=118, initial_indent="# ", subsequent_indent="# ", break_on_hyphens=False)
            + f'\n\ncontexts = {{ pin = "{name}", file = "contexts.jsonl" }}\n\n')
    fam = ("\n# The retrieval family: each row's instruction is its own generated question (the fill 'question'; the "
           "phrasing\n# templates per subtype are in [provenance.rules] retrieval_phrasings). Thinking off, like "
           "code / dialogue / web.\n[families.retrieval]\nthinking = false\ntemplates = [\n"
           '  { name = "question", text = "{question}" },\n]\n')
    return head + body + fam + "\n" + _prov_lines(prov)


ADD_FAMILIES = (RETR_FAMILY, "copy", "chain", "tasks")


def build_added(model: str, context_len: int, answers_cap: int, pin: str, *, add_family: str, n_add: int | None = None,
                salt: str | None = None, exclude_pins: Sequence[str] | None = None, n_heldout_add: int | None = None,
                cache_dir: Path | None = None, config_out: Path | None = None,
                log: Callable[[str], None] = print, report_gates: bool = False) -> dict[str, Any]:
    """``pin`` = generic-selfstudy-v1's rows verbatim + ``n_add`` generated rows of ``add_family``:
    ``retrieval`` (:func:`_build_added_retrieval`; ``n_add`` = 276 = the base rows per family) or ``copy``
    (:func:`_build_added_copy`; ``n_add`` default :data:`COPY_ROWS`, ``n_heldout_add`` of them held out)."""
    if add_family == RETR_FAMILY:
        if n_heldout_add is not None:
            raise ValueError("--add-heldout applies to --add-family copy only (retrieval: 20 per family)")
        return _build_added_retrieval(model, context_len, answers_cap, pin, add_family=add_family,
                                      n_add=276 if n_add is None else n_add, salt=salt or RETR_SALT,
                                      exclude_pins=RETR_EXCLUDE_PINS if exclude_pins is None else exclude_pins,
                                      cache_dir=cache_dir, config_out=config_out, log=log)
    if add_family == COPY_FAMILY:
        if exclude_pins is not None:
            raise ValueError("--add-family copy: the exclusions are COPY_EXCLUDE_PROMPT_PINS / COPY_EXCLUDE_POOL_PINS")
        return _build_added_copy(model, context_len, answers_cap, pin, n_add=COPY_ROWS if n_add is None else n_add,
                                 n_heldout_add=COPY_HELDOUT if n_heldout_add is None else n_heldout_add,
                                 salt=salt or COPY_SALT, cache_dir=cache_dir, config_out=config_out, log=log)
    if add_family == CHAIN_FAMILY:
        if exclude_pins is not None:
            raise ValueError("--add-family chain: the exclusions are CHAIN_EXCLUDE_PROMPT_PINS / COPY_EXCLUDE_POOL_PINS")
        return _build_added_chain(model, context_len, answers_cap, pin, n_add=CHAIN_ROWS if n_add is None else n_add,
                                  n_heldout_add=CHAIN_HELDOUT if n_heldout_add is None else n_heldout_add,
                                  salt=salt or CHAIN_SALT, cache_dir=cache_dir, config_out=config_out, log=log)
    if report_gates and add_family != "tasks":
        raise ValueError("--report-gates applies to --add-family tasks only")
    if add_family == "tasks":
        if exclude_pins is not None:
            raise ValueError("--add-family tasks: the exclusions are TASKS_EXCLUDE_PROMPT_PINS / TASKS_EXCLUDE_POOL_PINS")
        return _build_added_tasks(model, context_len, answers_cap, pin, n_add=TASKS_ROWS if n_add is None else n_add,
                                  n_heldout_add=TASKS_HELDOUT if n_heldout_add is None else n_heldout_add,
                                  salt=salt or TASKS_SALT, cache_dir=cache_dir, config_out=config_out, log=log,
                                  gates=not report_gates)
    raise ValueError(f"--add-family: one of {ADD_FAMILIES}, got {add_family!r}")


def _build_added_retrieval(model: str, context_len: int, answers_cap: int, pin: str, *, add_family: str, n_add: int,
                           salt: str = RETR_SALT, exclude_pins: Sequence[str] = RETR_EXCLUDE_PINS,
                           cache_dir: Path | None = None, config_out: Path | None = None,
                           log: Callable[[str], None] = print) -> dict[str, Any]:
    """``pin`` = generic-selfstudy-v1's rows verbatim + ``n_add`` rows of the ``retrieval`` family, interleaved as
    row i = FAMILIES6[i % 6] (v1 row j -> 6 * (j // 5) + j % 5; held-out = the first 120 = 20 per family). Writes
    ``data/<pin>/{contexts.jsonl, retrieval_facts.json, MANIFEST.json}`` (+ the TOML)."""
    from kvt.config.load import load_prompts
    from kvt.data import retrieval_gen as RG
    from kvt.models.chat import for_spec
    from kvt.models.thinking import prompt_row_thinking

    if add_family != RETR_FAMILY:
        raise ValueError(f"--add-family: only {RETR_FAMILY!r} is implemented")
    t0 = time.time()
    cfg = load_prompts(TEMPLATE_SET)
    spec, tok, fp = _tokenizer(model, cache_dir)
    check_base_tokenizer(cfg, spec, fp)
    fmt = for_spec(spec)
    thinking = {f: prompt_row_thinking(cfg.families[f].thinking, spec, None, None) for f in FAMILIES}
    thinking[RETR_FAMILY] = prompt_row_thinking(False, spec, None, None)
    fit = BudgetFit(tok, fmt, thinking, context_len, answers_cap)
    _man, base_sha, base = read_pin(cfg.contexts.pin, cfg.contexts.file)
    per = len(base) // len(FAMILIES)
    if n_add != per or len(base) != per * len(FAMILIES):
        raise ValueError(f"--retr-rows {n_add} must equal the base set's rows per family ({per})")
    exclude: set[str] = set()
    for ep in exclude_pins:
        _m, _s, rows_ = read_pin(ep, "contexts.jsonl")
        exclude |= {r["id"].split(":", 1)[1].rsplit("#", 1)[0] for r in rows_ if r["family"] == "web"}
    long_man, long_sha, long_rows = read_pin(LONG_UNITS_PIN)
    web = [r for r in long_rows if r["key"] == "web"]
    retr, side = retrieval_rows(web, exclude, n_add, fit, salt, log)
    by_fam = {f: [r for r in base if r["family"] == f] for f in FAMILIES}
    by_fam[RETR_FAMILY] = [r.pin_row() for r in retr]
    out: list[dict[str, Any]] = []
    pos: Counter[str] = Counter()
    for i in range(per * len(FAMILIES6)):
        f = FAMILIES6[i % len(FAMILIES6)]
        out.append(by_fam[f][pos[f]])
        pos[f] += 1
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out).encode("utf-8")
    side_bytes = (json.dumps(side, ensure_ascii=False, indent=0) + "\n").encode("utf-8")
    ntok: dict[str, list[int]] = {f: [] for f in FAMILIES6}
    base_out = [r for r in out if r["family"] != RETR_FAMILY]
    for r, n_u in zip(base_out, base_user_tokens(cfg, fmt, tok, thinking, base_out), strict=True):
        ntok[r["family"]].append(n_u + fit.tail[r["family"]])
    ntok[RETR_FAMILY] = [r.prompt_tokens for r in retr]
    if max(max(v) for v in ntok.values()) > fit.budget:
        raise AssertionError("a row's whole prompt exceeds context_len - answers_cap")
    counts = retrieval_counts(side)
    b = fit.budget
    rules = dict(cfg.provenance.rules)
    rules.update({
        "rows": f"{per * 6:,} rows = {per} per family, interleaved (row i = family (code, dialogue, web, puzzle, "
                "chat, retrieval)[i % 6]); the first 120 rows (20 per family) are the held-out rows, train = the "
                "next 1,536",
        "base_rows": f"code / dialogue / web / puzzle / chat rows = generic-selfstudy-v1's {len(base):,} rows verbatim "
                     f"(pin generic-selfstudy-v1 contexts.jsonl sha256 {base_sha}; same ids, contexts, fill, "
                     "templates), v1 row j at position 6 * (j // 5) + j % 5; their own build rules (context_cap 7,500, "
                     "max_prompt 8,192) are v1's",
        "row_id": rules["row_id"] + "; retrieval rows: retrieval:<haystack uid>#0",
        "retrieval_length": f"row k's target whole prompt = round(2 ** (10 + (log2({b}) - 10) * u)) tokens, u = the "
                            "first draw of Random(int(sha256(salt \\0 'row' \\0 k))); the whole prompt (receiver "
                            "head + context + '\\n\\n' + question + assistant-open tail) is cut to <= the target "
                            f"(<= context_len - answers_cap = {b:,}); a target below question + records + "
                            f"{RETR_MIN_HAY} haystack tokens is raised to that",
        "retrieval_haystack": "one FineWeb-long document per row from pin generic-selfstudy-long-units-v1 "
                              f"(sha256 {long_sha[:12]}...; self-study + stream sides, never the pool side, "
                              "decontaminated as v1), minus every doc used by a web row of "
                              + ", ".join(exclude_pins) + "; candidates in sha256(salt \\0 'haystack' \\0 uid) "
                              "order, rows take docs in decreasing target order, each the first unused doc whose "
                              "natural length >= its haystack need + 64; the doc head is cut by the head_tokens rule",
        "retrieval_subtypes": "row k's subtype = (kv, multihop, ordinal, aggregate)[k % 4] (69 each); kv = key -> "
                              "high-entropy value (uuid / hex / code / long number) with look-alike keys, 1 or 2 "
                              "asked; multihop = 2-5 hop reference chains + 2-3 distractor chains (one from a "
                              "look-alike node); ordinal = 3-6 near-identical records of one subject among look-alike "
                              "subjects, the n-th / last asked; aggregate = 6-16 labelled items, count / most "
                              "frequent / list of a category (kvt/data/retrieval_gen.py)",
        "retrieval_insertion": "records at the haystack boundary (text start, paragraph start, sentence start, end) "
                               "nearest a uniform fraction of the way through it (sorted for ordinal / aggregate so "
                               "text order = record order); at a paragraph start / the end a record is its own line, "
                               "else its own sentence; every record appears exactly once (checked)",
        "retrieval_salt": salt,
        "retrieval_phrasings": json.dumps(RG.PHRASINGS, sort_keys=True),
        "retrieval_banned": "no record or question contains " + ", ".join(repr(x) for x in RG.BANNED)
                            + " (no RULER template / essay / noise text)",
        "retrieval_counts": json.dumps(counts, sort_keys=True),
        "retrieval_sidecar": "retrieval_facts.json: per retrieval row id, k, subtype, target / prompt tokens, "
                             "haystack uid + side, the inserted records (text, char offset), question, intended "
                             "answer, generator detail (not used in training)",
    })
    prov = {"context_cap": b, "max_prompt": b, "context_len": context_len, "answers_cap": answers_cap,
            "count_tokenizer": {"cut": f"{spec.tokenizer_id}@{spec.tokenizer_revision}", "fingerprint": fp,
                                "base_rows": "generic-selfstudy-v1's (cut Qwen/Qwen3-8B, pack Qwen/Qwen3-1.7B)"},
            "derived_from": {"builder": "kvt/data/selfstudy_build.py + kvt/data/retrieval_gen.py (python -m "
                                        "kvt.data.selfstudy_build build --add-family retrieval)",
                             "base_pin": TEMPLATE_SET, "base_sha256": base_sha, "long_units_pin": LONG_UNITS_PIN,
                             "long_units_sha256": long_sha, "model": spec.name},
            "rules": dict(sorted(rules.items()))}
    base_dir = paths.hot(paths.data_rel(pin))
    write_bytes_atomic(base_dir / "contexts.jsonl", payload)
    write_bytes_atomic(base_dir / "retrieval_facts.json", side_bytes)
    st = {f: {"rows": len(ntok[f]), "heldout": sum(r["family"] == f for r in out[:120]),
              "prompt_tokens_p10_p50_p90_max": _q(ntok[f])} for f in FAMILIES6}
    write_json_atomic(base_dir / "MANIFEST.json", {
        "pin": pin, "files": [{"path": "contexts.jsonl", "size": len(payload), "sha256": sha256_bytes(payload)},
                              {"path": "retrieval_facts.json", "size": len(side_bytes),
                               "sha256": sha256_bytes(side_bytes)}],
        "source": f"python -m kvt.data.selfstudy_build build --model {model} --context-len {context_len} "
                  f"--answers-cap {answers_cap} --add-family {add_family} --retr-rows {n_add} --retr-salt {salt} "
                  f"--out-pin {pin}",
        "provenance": prov, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stats": {"rows": len(out), "heldout": 120, "thinking": thinking, "per_family": st, "retrieval": counts,
                  "built_seconds": round(time.time() - t0)}})
    if config_out is not None:
        config_out.write_text(config_toml_added(pin, prov, model=spec.name, context_len=context_len,
                                                answers_cap=answers_cap, n_add=n_add, salt=salt))
    return {"pin": pin, "sha256": sha256_bytes(payload), "rows": len(out), "per_family": st, "retrieval": counts,
            "seconds": round(time.time() - t0)}


# ------------------------------------------------------------------------------------------------- copy family
COPY_FAMILY = "copy"
COPY_SALT = "generic-copy-v1"
COPY_ROWS, COPY_HELDOUT = 590, 45     # 590 / (1,380 + 590) = 30%; held out 45 / 145 = 31%, train 545 / 1,825 = 30%
COPY_MIN_HAY = 200                    # haystack tokens at least (a target too small for the blocks is raised)
COPY_LOG2_LO = 10.0                   # targets: 2 ** U(10, log2(L - A)) whole-prompt tokens (1,024 - 8,192 at L = 9,216)
COPY_SIDES = ("stream",)              # the stream side of the long units (as the stage-1 pool's retrieval haystacks)
COPY_EXCLUDE_PROMPT_PINS = (TEMPLATE_SET, "generic-selfstudy-L32k-qwen3-v1", "generic-selfstudy-retr-qwen3-v1")
COPY_EXCLUDE_POOL_PINS = ("generic-mix-v1", "generic-mix-v1-mistral-128b", "generic-mix-v1-glm5.3",
                          "generic-mix-v1-gemma4", "generic-mix-v1-retr")


def interleave(base: Sequence[Any], add: Sequence[Any]) -> list[Any]:
    """``base`` and ``add`` merged in their own orders, position i of the ``b + c`` rows taking the next ``add`` row
    iff ``floor((i + 1) c / (b + c)) > floor(i c / (b + c))`` (evenly spread, exactly ``c`` added rows)."""
    b, c = len(base), len(add)
    out, ib, ia = [], 0, 0
    for i in range(b + c):
        if (i + 1) * c // (b + c) > i * c // (b + c):
            out.append(add[ia])
            ia += 1
        else:
            out.append(base[ib])
            ib += 1
    assert ib == b and ia == c
    return out


def copy_rows(cands: Sequence[Mapping[str, Any]], n: int, fit: BudgetFit, salt: str,
              log: Callable[[str], None] = print) -> tuple[list[Built], list[dict[str, Any]]]:
    """``n`` rows of the copy family (:mod:`kvt.data.copy_gen`) and their sidecar records, in k order.

    Row k: ``rng = Random(sha256(salt \\0 row \\0 k))``; target whole prompt ``round(2 ** U(10, log2(L - A)))`` (first
    draw); subtype ``SUBTYPES[k % 5]``; table / log / chain / freq: size (second draw) and the task from
    ``Random(sha256(salt \\0 block \\0 k))`` sized by :func:`kvt.data.copy_gen.plan`, block positions from ``rng``;
    span: the paragraph drawn by ``Random(sha256(salt \\0 span \\0 k))`` from the cut haystack. Haystacks: ``cands``
    (already filtered, in salted order); rows in decreasing target order (ties: k) take the first unused doc whose
    natural length covers the need + 64 (span rows: whose cut also holds an eligible paragraph); the doc head is cut
    by the head_tokens rule so the whole prompt (blocks inserted, question) is <= the target."""
    import random

    from kvt.data import copy_gen as CG

    F = COPY_FAMILY

    def over(q: str) -> int:
        return fit.prompt_tokens(F, "", q)

    plans: list[dict[str, Any]] = []
    for k in range(n):
        rng = random.Random(int(_hs(salt, "row", str(k)), 16))
        target = min(fit.budget, CG.log_uniform(rng, 2 ** COPY_LOG2_LO, fit.budget))
        st = CG.SUBTYPES[k % len(CG.SUBTYPES)]
        pl: dict[str, Any] = {"k": k, "subtype": st, "target": target, "raised": False, "size": 0}
        if st == "span":
            q_est = CG.PHRASINGS["span"]["question"][0].format(start=" ".join(["placeholder"] * CG.SPAN_WORDS))
            pl.update(need=target - over(q_est), q_est=q_est, seed=int(_hs(salt, "span", str(k)), 16))
        else:
            task, t2, raised, need, size = CG.plan(st, rng, int(_hs(salt, "block", str(k)), 16), target, fit.count,
                                                   over, COPY_MIN_HAY)
            if t2 > fit.budget:
                raise RuntimeError(f"copy row {k}: question + blocks + {COPY_MIN_HAY} haystack tokens exceed L - A")
            pl.update(task=task, target=t2, raised=raised, need=need, size=size,
                      fracs=[rng.random() for _ in task.blocks])
        plans.append(pl)

    def realise(pl: Mapping[str, Any], text: str) -> tuple[str, Any, list[int]] | None:
        if pl["subtype"] == "span":
            q = pl["q_est"]
            for _ in range(6):
                cut = head_cut(fit.tok, text, pl["need"],
                               lambda c, q=q: fit.prompt_tokens(F, c, q) <= pl["target"]).rstrip()
                t = CG.span_task(random.Random(pl["seed"]), cut, fit.count)
                if t is None:
                    return None
                if fit.prompt_tokens(F, cut, t.question) <= pl["target"]:
                    return cut, t, []
                q = t.question
            return None
        t = pl["task"]

        def ins(c: str) -> str:
            return CG.insert_blocks(c.rstrip(), t.blocks, pl["fracs"], t.sep)[0].rstrip()

        cut = head_cut(fit.tok, text, pl["need"], lambda c: fit.prompt_tokens(F, ins(c), t.question) <= pl["target"])
        ctx, offs = CG.insert_blocks(cut.rstrip(), t.blocks, pl["fracs"], t.sep)
        return ctx.rstrip(), t, offs

    known: dict[str, tuple[int, bool]] = {}
    used: set[str] = set()
    got_of: dict[int, tuple[Mapping[str, Any], tuple[str, Any, list[int]]]] = {}
    skipped: Counter[str] = Counter()
    for pl in sorted(plans, key=lambda p: (-p["target"], p["k"])):
        want = pl["need"] + 64
        for u in cands:
            if u["uid"] in used:
                continue
            got = known.get(u["uid"])
            if got is None or (not got[1] and got[0] < want):
                got = known[u["uid"]] = natural_tokens(fit, u["text"], want)
            if got[0] < want:
                continue
            r = realise(pl, u["text"])
            if r is None:
                skipped[pl["subtype"]] += 1
                continue
            used.add(u["uid"])
            got_of[pl["k"]] = (u, r)
            break
        else:
            raise RuntimeError(f"copy row {pl['k']}: no unused haystack reaches {want} tokens")
    rows, side = [], []
    for pl in plans:
        u, (ctx, t, offs) = got_of[pl["k"]]
        bad = CG.verify(ctx, t) + [f"banned phrase {b!r}" for b in CG.banned_in(t)]
        if bad:
            raise AssertionError(f"copy row {pl['k']} ({t.subtype}): {bad}")
        rid = f"{F}:{u['uid']}#0"
        n_prompt = fit.prompt_tokens(F, ctx, t.question)
        if not n_prompt <= pl["target"] <= fit.budget:
            raise AssertionError(f"copy row {pl['k']}: prompt {n_prompt} > target {pl['target']} or L - A")
        n_ctx = fit.count(ctx)
        rows.append(Built(rid, F, "fineweb" if t.subtype == "span" else "fineweb+synthetic", "question", ctx,
                          {"question": t.question}, n_prompt, n_ctx,
                          {"subtype": t.subtype, "target": pl["target"], "side": u["side"]}))
        side.append({"id": rid, "k": pl["k"], "subtype": t.subtype, "target_tokens": pl["target"],
                     "target_raised": pl["raised"], "size": pl["size"], "prompt_tokens": n_prompt,
                     "context_tokens": n_ctx, "gold_tokens": fit.count(t.gold),
                     "haystack": {"uid": u["uid"], "side": u["side"]},
                     "blocks": [{"text": b, "offset": o} for b, o in zip(t.blocks, offs, strict=True)],
                     "question": t.question, "gold": t.gold, "detail": t.detail})
    log(f"[selfstudy] copy: {len(rows)} rows, {len(known)} haystack candidates measured, span docs without an "
        f"eligible paragraph {dict(skipped)}")
    return rows, side


def copy_counts(side: Sequence[Mapping[str, Any]], heldout: set[str]) -> dict[str, Any]:
    """Per-subtype counts and token quantiles of the copy rows (the provenance's copy_counts)."""
    from kvt.data import copy_gen as CG

    out: dict[str, Any] = {}
    for st in CG.SUBTYPES:
        rs = [r for r in side if r["subtype"] == st]
        d = [r["detail"] for r in rs]
        c: dict[str, Any] = {"rows": len(rs), "heldout": sum(r["id"] in heldout for r in rs),
                             "target_p10_p50_p90_max": _q([r["target_tokens"] for r in rs]),
                             "prompt_p10_p50_p90_max": _q([r["prompt_tokens"] for r in rs]),
                             "context_p10_p50_p90_max": _q([r["context_tokens"] for r in rs]),
                             "gold_tokens_p10_p50_p90_max": _q([r["gold_tokens"] for r in rs]),
                             "targets_raised": sum(r["target_raised"] for r in rs)}
        if st == "span":
            c["span_tokens_p10_p50_p90_max"] = _q([x["span_tokens"] for x in d])
        elif st == "table":
            c.update(formats=dict(Counter(x["format"] for x in d)), id_kinds=dict(Counter(x["id_kind"] for x in d)),
                     value_kinds=dict(Counter(x["value_kind"] for x in d)),
                     rows_p10_p50_p90_max=_q([x["rows"] for x in d]),
                     asked=dict(sorted(Counter(len(x["asked"]) for x in d).items())),
                     lookalike_rows=sum(x["lookalikes"] for x in d))
        elif st == "log":
            c.update(formats=dict(Counter(x["format"] for x in d)), lines_p10_p50_p90_max=_q([x["lines"] for x in d]),
                     matches=dict(sorted(Counter(x["matches"] for x in d).items())))
        elif st == "chain":
            c.update(styles=dict(Counter(x["style"] for x in d)),
                     vars=dict(sorted(Counter(x["vars"] for x in d).items())),
                     value_kinds=dict(Counter(x["value_kind"] for x in d)))
        else:
            c.update(kinds=dict(Counter(x["kind"] for x in d)), tags_p10_p50_p90_max=_q([x["tags"] for x in d]))
        out[st] = c
    out["haystack_sides"] = dict(Counter(r["haystack"]["side"] for r in side))
    lens = [r["context_tokens"] for r in side]
    out["context_tokens_by_octave"] = {f"{2 ** e}-{2 ** (e + 1)}": sum(2 ** e <= x < 2 ** (e + 1) for x in lens)
                                       for e in range(9, 14)}
    ratio = sorted(r["prompt_tokens"] / r["target_tokens"] for r in side)
    out["achieved_over_target_p10_p50_min"] = [round(ratio[len(ratio) // 10], 3), round(ratio[len(ratio) // 2], 3),
                                               round(ratio[0], 3)]
    return out


def config_toml_copy(name: str, prov: Mapping[str, Any], *, model: str, context_len: int, answers_cap: int,
                     n_add: int, n_heldout_add: int, n_rows: int, n_heldout: int, salt: str,
                     root: Path | None = None) -> str:
    """``configs/prompts/<name>.toml`` of a v1 + copy set: v1's families / templates / assign / assemble verbatim plus
    the copy family (one template ``{question}``: each row's question is its fill), and the provenance."""
    src = ((root or paths.configs_dir()) / "prompts" / f"{TEMPLATE_SET}.toml").read_text()
    i, j = src.index("# Row r of family f gets template"), src.index("# How the contexts were BUILT")
    body = src[i:j].rstrip() + "\n"
    cmd = (f"python -m kvt.data.selfstudy_build build --model {model} --context-len {context_len} --answers-cap "
           f"{answers_cap} --length-rule budget --add-family copy --add-rows {n_add} --add-heldout {n_heldout_add} "
           f"--add-salt {salt} "
           f"--out-pin {name}")
    what = (f"{name}: generic-selfstudy-v1's 1,380 rows verbatim (same ids, contexts, instructions) plus a 6th family "
            f"'copy' of {n_add} rows ({n_add / n_rows:.0%} of the set) whose WHOLE answer is a verbatim copy from the "
            "context or computed from it: repeat a paragraph given its first 8 words, look up 3-8 high-entropy ids in "
            "an inserted CSV / JSON table, grep a synthetic log for one request id, resolve a shell / dotenv / make "
            "variable chain, and the 10 most frequent tags of a Zipf tag list (one FineWeb-long haystack per row, our "
            "own phrasings, no RULER template; see [provenance.rules] copy_*). Each copy row's whole prompt (receiver "
            f"{model}'s chat head + context + question + assistant-open tail) hits a target drawn log2-uniform in "
            f"[1024, {context_len} - {answers_cap}] tokens of {model}'s tokenizer. Rows: the first {n_heldout} rows "
            f"(v1's 100 held-out rows + {n_heldout_add} copy rows) are held out, then the 1,280 v1 train rows + "
            f"{n_add - n_heldout_add} copy rows, copy rows spread evenly in each block. The generator's gold answers "
            f"are in the pin's copy_facts.json (not used in training). Built by {cmd} (kvt/data/selfstudy_build.py + "
            "kvt/data/copy_gen.py).")
    head = (textwrap.fill(what, width=118, initial_indent="# ", subsequent_indent="# ", break_on_hyphens=False)
            + f'\n\ncontexts = {{ pin = "{name}", file = "contexts.jsonl" }}\n\n')
    fam = ("\n# The copy family: each row's instruction is its own generated question (the fill 'question'; the "
           "phrasing\n# templates per subtype are in [provenance.rules] copy_phrasings). Thinking off, like code / "
           "dialogue / web.\n[families.copy]\nthinking = false\ntemplates = [\n"
           '  { name = "question", text = "{question}" },\n]\n')
    return head + body + fam + "\n" + _prov_lines(prov)


def _build_added_copy(model: str, context_len: int, answers_cap: int, pin: str, *, n_add: int, n_heldout_add: int,
                      salt: str, cache_dir: Path | None = None, config_out: Path | None = None,
                      log: Callable[[str], None] = print) -> dict[str, Any]:
    """``pin`` = generic-selfstudy-v1's rows verbatim + ``n_add`` copy rows (:func:`copy_rows`): held-out block =
    v1's first 100 rows :func:`interleave`-d with the first ``n_heldout_add`` copy rows, then v1's 1,280 train rows
    with the rest. Writes ``data/<pin>/{contexts.jsonl, copy_facts.json, MANIFEST.json}`` (+ the TOML)."""
    from kvt.config.load import load_prompts
    from kvt.data import copy_gen as CG
    from kvt.data.pool import haystack_candidates
    from kvt.models.chat import for_spec
    from kvt.models.thinking import prompt_row_thinking

    t0 = time.time()
    if not 0 < n_heldout_add < n_add:
        raise ValueError(f"--add-heldout {n_heldout_add} must lie in (0, --add-rows {n_add})")
    cfg = load_prompts(TEMPLATE_SET)
    spec, tok, fp = _tokenizer(model, cache_dir)
    check_base_tokenizer(cfg, spec, fp)
    fmt = for_spec(spec)
    thinking = {f: prompt_row_thinking(cfg.families[f].thinking, spec, None, None) for f in FAMILIES}
    thinking[COPY_FAMILY] = prompt_row_thinking(False, spec, None, None)
    fit = BudgetFit(tok, fmt, thinking, context_len, answers_cap)
    _man, base_sha, base = read_pin(cfg.contexts.pin, cfg.contexts.file)
    if len(base) <= N_HELDOUT:
        raise ValueError(f"{cfg.contexts.pin}: {len(base)} rows")
    cands, hinfo = haystack_candidates(LONG_UNITS_PIN, salt=salt, sides=COPY_SIDES,
                                       exclude_prompt_pins=COPY_EXCLUDE_PROMPT_PINS,
                                       exclude_pool_pins=COPY_EXCLUDE_POOL_PINS)
    log(f"[selfstudy] copy haystack candidates: {hinfo}")
    copy, side = copy_rows(cands, n_add, fit, salt, log)
    add = [r.pin_row() for r in copy]
    out = interleave(base[:N_HELDOUT], add[:n_heldout_add]) + interleave(base[N_HELDOUT:], add[n_heldout_add:])
    n_held = N_HELDOUT + n_heldout_add
    held_ids = {r["id"] for r in out[:n_held]}
    pos = {r["id"]: i for i, r in enumerate(out)}
    for s in side:
        s["position"], s["heldout"] = pos[s["id"]], s["id"] in held_ids
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out).encode("utf-8")
    side_bytes = (json.dumps(side, ensure_ascii=False, indent=0) + "\n").encode("utf-8")
    fams = (*FAMILIES, COPY_FAMILY)
    ntok: dict[str, list[int]] = {f: [] for f in fams}
    nuser: list[int] = []
    base_out = [r for r in out if r["family"] != COPY_FAMILY]
    for r, n_u in zip(base_out, base_user_tokens(cfg, fmt, tok, thinking, base_out), strict=True):
        nuser.append(n_u)
        ntok[r["family"]].append(n_u + fit.tail[r["family"]])
    ntok[COPY_FAMILY] = [r.prompt_tokens for r in copy]
    if max(nuser) > fit.budget or max(ntok[COPY_FAMILY]) > fit.budget:
        raise AssertionError("a v1 row's user turn or a copy row's whole prompt exceeds context_len - answers_cap")
    counts = copy_counts(side, held_ids)
    b = fit.budget
    n_rows = len(out)
    n_train = n_rows - n_held
    rules = dict(cfg.provenance.rules)
    rules.update({
        "rows": f"{n_rows:,} rows = generic-selfstudy-v1's {len(base):,} + {n_add} copy rows ({n_add / n_rows:.1%}); "
                f"held-out = the first {n_held} rows = v1's {N_HELDOUT} held-out rows + copy rows 0-{n_heldout_add - 1}"
                f" ({n_heldout_add / n_held:.1%} copy), train = the next {n_train:,} = v1's {len(base) - N_HELDOUT:,} "
                f"train rows + copy rows {n_heldout_add}-{n_add - 1} ({(n_add - n_heldout_add) / n_train:.1%} copy); "
                "in each block (b base + c copy rows, each in its own order) position i holds the next copy row iff "
                "floor((i + 1) c / (b + c)) > floor(i c / (b + c))",
        "base_rows": f"code / dialogue / web / puzzle / chat rows = generic-selfstudy-v1's {len(base):,} rows verbatim "
                     f"and in v1 order (pin generic-selfstudy-v1 contexts.jsonl sha256 {base_sha}; same ids, contexts, "
                     f"fill, templates); their own build rules (context_cap 7,500, max_prompt 8,192) are v1's; every v1 "
                     f"user turn <= {b:,} {spec.name} tokens (max {max(nuser):,}; whole prompt incl. the "
                     f"assistant-open tail max {max(max(ntok[f]) for f in FAMILIES):,})",
        "row_id": rules["row_id"] + "; copy rows: copy:<haystack uid>#0",
        "copy_length": f"row k's target whole prompt = round(2 ** (10 + (log2({b}) - 10) * u)) tokens, u = the first "
                       "draw of Random(int(sha256(salt \\0 'row' \\0 k))); the whole prompt (receiver head + context + "
                       "'\\n\\n' + question + assistant-open tail) is cut to <= the target (<= context_len - "
                       f"answers_cap = {b:,}); a target below question + blocks + {COPY_MIN_HAY} haystack tokens is "
                       "raised to that",
        "copy_haystack": "one FineWeb-long document per row from pin generic-selfstudy-long-units-v1 "
                         f"(sha256 {hinfo['haystack_sha256'][:12]}...; side(s) {', '.join(COPY_SIDES)} only, never "
                         "the pool side, decontaminated as v1), minus every doc used by a web / retrieval / copy row of "
                         + ", ".join(COPY_EXCLUDE_PROMPT_PINS) + " and every part of the stage-1 pools "
                         + ", ".join(COPY_EXCLUDE_POOL_PINS) + f" ({hinfo['candidates']:,} candidates; "
                         "kvt.data.pool.haystack_candidates, the pool retrieval family's rule); candidates in "
                         "sha256(salt \\0 'haystack' \\0 uid) order, rows take docs in decreasing target order, each "
                         "the first unused doc whose natural length >= its haystack need + 64 (span rows: and whose cut "
                         "holds an eligible paragraph); the doc head is cut by the head_tokens rule",
        "copy_subtypes": f"row k's subtype = (span, table, log, chain, freq)[k % 5] ({n_add // 5} each); span = repeat "
                         f"the paragraph (one haystack line, not the last, {CG.SPAN_TOKENS[0]}-{CG.SPAN_TOKENS[1]} "
                         f"tokens) that begins with its first {CG.SPAN_WORDS} words (start and paragraph unique in the "
                         f"context, drawn by Random(sha256(salt \\0 'span' \\0 k))); table = CSV / JSON block of "
                         f"{CG.SIZES['table'][0]}-{CG.SIZES['table'][1]} rows (id uuid / hex / base64, a low-entropy "
                         "column, a value uuid / hex / base64 / 7-12 digit number), one-character look-alikes of the "
                         "asked ids, 3-8 ids asked, answer 'id: value' lines in the order asked; log = "
                         f"{CG.SIZES['log'][0]}-{CG.SIZES['log'][1]}+ synthetic log lines (iso / clf / logfmt) with "
                         "UUID request ids, the asked id on 2-6 lines and a look-alike (same first 19 characters) on "
                         "1-3, answer = those lines verbatim in order; chain = shell / dotenv / make assignments, a "
                         f"chain of {CG.CHAIN_VARS[0]}-{CG.CHAIN_VARS[1]} variables ending in a high-entropy literal + "
                         "2-4 distractor chains (one from a one-character look-alike of a chain variable), one line "
                         "each spread through the haystack, answer 'A -> B -> ... -> value'; freq = "
                         f"{CG.SIZES['freq'][0]}-{CG.SIZES['freq'][1]} tags (25-70 invented words or code identifiers, "
                         "Zipf s ~ U(0.9, 1.3), top 11 counts distinct), answer the 10 most frequent as 'tag: count' "
                         "lines; sizes drawn uniform (second draw of the row rng), the block from Random(sha256(salt "
                         f"\\0 'block' \\0 k)), shrunk by 15% steps (to the minimum) until it is <= {CG.BLOCK_SHARE} of "
                         "target - question (kvt/data/copy_gen.py)",
        "copy_insertion": "table / log / freq: one block at the haystack boundary (text start, paragraph start, "
                          "sentence start, end) nearest a uniform fraction of the way through it, with a blank line "
                          "before and after; chain: each assignment line at its own uniform fraction, on a line of its "
                          "own; at a sentence start the line is broken there (the space before it dropped); every "
                          "block appears exactly once (checked)",
        "copy_checks": "every row re-derived from its final context (kvt.data.copy_gen.verify): span and its quoted "
                       "start occur exactly once; every asked table id on exactly one line, with its value; the "
                       "request-id grep equals the gold lines; the chain re-resolved by parsing the context equals the "
                       "gold; the tags re-counted from the block give the gold top 10 (top 11 distinct)",
        "copy_salt": salt,
        "copy_thinking": "off (through the receiver's thinking rule: toggle = off)",
        "copy_phrasings": json.dumps(CG.PHRASINGS, sort_keys=True),
        "copy_banned": "no generated block or question contains " + ", ".join(repr(x) for x in CG.BANNED)
                       + " (no RULER template / essay / noise text)",
        "copy_counts": json.dumps(counts, sort_keys=True),
        "copy_sidecar": "copy_facts.json: per copy row id, k, position, heldout, subtype, target / prompt / context / "
                        "gold tokens, size, haystack uid + side, the inserted blocks (text, char offset), question, "
                        "gold answer (the generator's; the stage-2 target is the receiver's own answer), generator "
                        "detail (not used in training)",
    })
    prov = {"context_cap": b, "max_prompt": b, "context_len": context_len, "answers_cap": answers_cap,
            "count_tokenizer": {"cut": f"{spec.tokenizer_id}@{spec.tokenizer_revision}", "fingerprint": fp,
                                "base_rows": "generic-selfstudy-v1's (cut Qwen/Qwen3-8B, pack Qwen/Qwen3-1.7B)"},
            "derived_from": {"builder": "kvt/data/selfstudy_build.py + kvt/data/copy_gen.py (python -m "
                                        "kvt.data.selfstudy_build build --add-family copy)",
                             "base_pin": TEMPLATE_SET, "base_sha256": base_sha, "long_units_pin": LONG_UNITS_PIN,
                             "long_units_sha256": hinfo["haystack_sha256"], "model": spec.name},
            "rules": dict(sorted(rules.items()))}
    base_dir = paths.hot(paths.data_rel(pin))
    write_bytes_atomic(base_dir / "contexts.jsonl", payload)
    write_bytes_atomic(base_dir / "copy_facts.json", side_bytes)
    st = {f: {"rows": len(ntok[f]), "heldout": sum(r["family"] == f for r in out[:n_held]),
              "prompt_tokens_p10_p50_p90_max": _q(ntok[f])} for f in fams}
    cmd = (f"python -m kvt.data.selfstudy_build build --model {model} --context-len {context_len} --answers-cap "
           f"{answers_cap} --length-rule budget --add-family copy --add-rows {n_add} --add-heldout {n_heldout_add} "
           f"--add-salt {salt} "
           f"--out-pin {pin}")
    write_json_atomic(base_dir / "MANIFEST.json", {
        "pin": pin, "files": [{"path": "contexts.jsonl", "size": len(payload), "sha256": sha256_bytes(payload)},
                              {"path": "copy_facts.json", "size": len(side_bytes),
                               "sha256": sha256_bytes(side_bytes)}],
        "source": cmd, "provenance": prov, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stats": {"rows": n_rows, "heldout": n_held, "train": n_train, "thinking": thinking, "per_family": st,
                  "copy": counts, "haystacks": hinfo, "built_seconds": round(time.time() - t0)}})
    if config_out is not None:
        config_out.write_text(config_toml_copy(pin, prov, model=spec.name, context_len=context_len,
                                               answers_cap=answers_cap, n_add=n_add, n_heldout_add=n_heldout_add,
                                               n_rows=n_rows, n_heldout=n_held, salt=salt))
    return {"pin": pin, "sha256": sha256_bytes(payload), "facts_sha256": sha256_bytes(side_bytes), "rows": n_rows,
            "heldout": n_held, "train": n_train, "per_family": st, "copy": counts, "seconds": round(time.time() - t0)}


# ------------------------------------------------------------------------------------------------- chain family
CHAIN_FAMILY = "chain"
CHAIN_SALT = "generic-chain-v1"
CHAIN_ROWS, CHAIN_HELDOUT = 400, 29   # 400 / (1,380 + 400) = 22.5%; held out 29 / 129 = 22.5%, train 371 / 1,651 = 22.5%
CHAIN_MIN_HAY = 200                   # haystack tokens at least (a target too small for the lines is raised)
CHAIN_LOG2_LO = 10.0                  # targets: 2 ** U(10, log2(L - A)) whole-prompt tokens (1,024 - 8,192 at L = 9,216)
CHAIN_EXCLUDE_PROMPT_PINS = (*COPY_EXCLUDE_PROMPT_PINS, "generic-selfstudy-copy-qwen3-v1")


def chain_rows(cands: Sequence[Mapping[str, Any]], n: int, fit: BudgetFit, salt: str,
               log: Callable[[str], None] = print) -> tuple[list[Built], list[dict[str, Any]]]:
    """``n`` rows of the chain family (:mod:`kvt.data.chain_gen`) and their sidecar records, in k order.

    Row k: ``rng = Random(sha256(salt \\0 row \\0 k))``; target whole prompt ``round(2 ** U(10, log2(L - A)))`` (first
    draw); (style, question mode) = :func:`kvt.data.chain_gen.row_kind` (``STYLES[k % 4]``, ``MODES[(k // 4) % 10]``:
    70% reverse, 30% forward in every style); the task from
    ``Random(sha256(salt \\0 block \\0 k))``; line positions = uniform fractions from ``rng`` (sorted when the row's
    lines keep their order). A target below question + lines + :data:`CHAIN_MIN_HAY` haystack tokens is raised to
    that. Haystacks as :func:`copy_rows`: ``cands`` in salted order, rows in decreasing target order (ties: k) take the
    first unused doc whose natural length covers the need + 64; the doc head is cut by the head_tokens rule so the
    whole prompt (lines inserted, question) is <= the target. Every row is re-derived by
    :func:`kvt.data.chain_gen.verify` and checked for banned phrases."""
    import random

    from kvt.data import chain_gen as CH
    from kvt.data import copy_gen as CG
    from kvt.data import retrieval_gen as RG

    F = CHAIN_FAMILY
    plans: list[dict[str, Any]] = []
    for k in range(n):
        rng = random.Random(int(_hs(salt, "row", str(k)), 16))
        target = min(fit.budget, CG.log_uniform(rng, 2 ** CHAIN_LOG2_LO, fit.budget))
        t = CH.make_task(*CH.row_kind(k), random.Random(int(_hs(salt, "block", str(k)), 16)))
        over = fit.prompt_tokens(F, "", t.question)
        blk = sum(fit.count(b) for b in t.blocks) + 2 * len(t.blocks)
        need = target - over - blk
        raised = need < CHAIN_MIN_HAY
        if raised:
            need, target = CHAIN_MIN_HAY, over + blk + CHAIN_MIN_HAY
        if target > fit.budget:
            raise RuntimeError(f"chain row {k}: question + lines + {CHAIN_MIN_HAY} haystack tokens exceed L - A")
        plans.append({"k": k, "task": t, "target": target, "raised": raised, "need": need,
                      "fracs": RG.fractions(rng, len(t.blocks), t.ordered)})

    def realise(pl: Mapping[str, Any], text: str) -> tuple[str, list[int]]:
        t = pl["task"]

        def ins(c: str) -> str:
            return CG.insert_blocks(c.rstrip(), t.blocks, pl["fracs"], t.sep)[0].rstrip()

        cut = head_cut(fit.tok, text, pl["need"], lambda c: fit.prompt_tokens(F, ins(c), t.question) <= pl["target"])
        ctx, offs = CG.insert_blocks(cut.rstrip(), t.blocks, pl["fracs"], t.sep)
        return ctx.rstrip(), offs

    known: dict[str, tuple[int, bool]] = {}
    used: set[str] = set()
    got_of: dict[int, tuple[Mapping[str, Any], tuple[str, list[int]]]] = {}
    for pl in sorted(plans, key=lambda p: (-p["target"], p["k"])):
        want = pl["need"] + 64
        for u in cands:
            if u["uid"] in used:
                continue
            got = known.get(u["uid"])
            if got is None or (not got[1] and got[0] < want):
                got = known[u["uid"]] = natural_tokens(fit, u["text"], want)
            if got[0] < want:
                continue
            used.add(u["uid"])
            got_of[pl["k"]] = (u, realise(pl, u["text"]))
            break
        else:
            raise RuntimeError(f"chain row {pl['k']}: no unused haystack reaches {want} tokens")
    rows, side = [], []
    for pl in plans:
        t = pl["task"]
        u, (ctx, offs) = got_of[pl["k"]]
        bad = CH.verify(ctx, t) + [f"banned phrase {b!r}" for b in CH.banned_in(t)]
        if bad:
            raise AssertionError(f"chain row {pl['k']} ({t.style} / {t.mode}): {bad}")
        rid = f"{F}:{u['uid']}#0"
        n_prompt = fit.prompt_tokens(F, ctx, t.question)
        if not n_prompt <= pl["target"] <= fit.budget:
            raise AssertionError(f"chain row {pl['k']}: prompt {n_prompt} > target {pl['target']} or L - A")
        n_ctx = fit.count(ctx)
        rows.append(Built(rid, F, "fineweb+synthetic", "question", ctx, {"question": t.question}, n_prompt, n_ctx,
                          {"style": t.style, "mode": t.mode, "target": pl["target"], "side": u["side"]}))
        side.append({"id": rid, "k": pl["k"], "style": t.style, "mode": t.mode, "ordered": t.ordered,
                     "target_tokens": pl["target"], "target_raised": pl["raised"], "prompt_tokens": n_prompt,
                     "context_tokens": n_ctx, "gold_tokens": fit.count(t.gold),
                     "haystack": {"uid": u["uid"], "side": u["side"]},
                     "blocks": [{"text": b, "offset": o} for b, o in zip(t.blocks, offs, strict=True)],
                     "question": t.question, "gold": t.gold, "detail": t.detail})
    log(f"[selfstudy] chain: {len(rows)} rows, {len(known)} haystack candidates measured")
    return rows, side


def chain_counts(side: Sequence[Mapping[str, Any]], heldout: set[str]) -> dict[str, Any]:
    """Per-style / per-mode counts and token quantiles of the chain rows (the provenance's chain_counts)."""
    from kvt.data import chain_gen as CH

    out: dict[str, Any] = {}
    for st in CH.STYLES:
        rs = [r for r in side if r["style"] == st]
        out[st] = {"rows": len(rs), "heldout": sum(r["id"] in heldout for r in rs),
                   "modes": dict(sorted(Counter(r["mode"] for r in rs).items())),
                   "ordered": sum(r["ordered"] for r in rs),
                   "context_p10_p50_p90_max": _q([r["context_tokens"] for r in rs] or [0])}
    d = [r["detail"] for r in side]
    out["modes"] = {m: {"rows": sum(r["mode"] == m for r in side),
                        "heldout": sum(r["mode"] == m and r["id"] in heldout for r in side),
                        "gold_tokens_p10_p50_p90_max": _q([r["gold_tokens"] for r in side if r["mode"] == m] or [0])}
                    for m in ("reverse", "forward")}
    out["hops"] = dict(sorted(Counter(x["hops"] for x in d).items()))
    out["distractor_chains"] = dict(sorted(Counter(len(x["distractor_chains"]) for x in d).items()))
    out["value_kinds"] = dict(sorted(Counter(x["value_kind"] for x in d).items()))
    out["lookalike_value_rows"] = sum(x["lookalike_value"] for x in d)
    out["shared_prefix_rows"] = sum(x["shared_prefix"] for x in d)
    out["lines_p10_p50_p90_max"] = _q([len(r["blocks"]) for r in side])
    out["targets_raised"] = sum(r["target_raised"] for r in side)
    out["prompt_p10_p50_p90_max"] = _q([r["prompt_tokens"] for r in side])
    out["haystack_sides"] = dict(Counter(r["haystack"]["side"] for r in side))
    lens = [r["context_tokens"] for r in side]
    out["context_tokens_by_octave"] = {f"{2 ** e}-{2 ** (e + 1)}": sum(2 ** e <= x < 2 ** (e + 1) for x in lens)
                                       for e in range(9, 14)}
    ratio = sorted(r["prompt_tokens"] / r["target_tokens"] for r in side)
    out["achieved_over_target_p10_p50_min"] = [round(ratio[len(ratio) // 10], 3), round(ratio[len(ratio) // 2], 3),
                                               round(ratio[0], 3)]
    return out


def config_toml_chain(name: str, prov: Mapping[str, Any], *, model: str, context_len: int, answers_cap: int,
                      n_add: int, n_heldout_add: int, n_rows: int, n_heldout: int, salt: str,
                      root: Path | None = None) -> str:
    """``configs/prompts/<name>.toml`` of a v1 + chain set: v1's families / templates / assign / assemble verbatim
    plus the chain family (one template ``{question}``: each row's question is its fill), and the provenance."""
    src = ((root or paths.configs_dir()) / "prompts" / f"{TEMPLATE_SET}.toml").read_text()
    i, j = src.index("# Row r of family f gets template"), src.index("# How the contexts were BUILT")
    body = src[i:j].rstrip() + "\n"
    cmd = (f"python -m kvt.data.selfstudy_build build --model {model} --context-len {context_len} --answers-cap "
           f"{answers_cap} --length-rule budget --add-family chain --add-rows {n_add} --add-heldout {n_heldout_add} "
           f"--add-salt {salt} "
           f"--out-pin {name}")
    what = (f"{name}: generic-selfstudy-v1's 1,380 rows verbatim (same ids, contexts, instructions) plus a 6th family "
            f"'chain' of {n_add} rows ({n_add / n_rows:.1%} of the set), the multi-hop ceiling test: name -> name -> "
            "literal assignment chains of 2-6 hops + 2-4 distractor chains (look-alike names / values), one line each "
            "spread through one FineWeb-long haystack, in shell / python / yaml-interpolation / prose formats; 70% of "
            "the questions ask the REVERSE direction (list every name that ends up holding a value), 30% forward (the "
            "value a name ends up with). Our own phrasings, no RULER template and no 'VAR' (see [provenance.rules] "
            f"chain_*). Each chain row's whole prompt (receiver {model}'s chat head + context + question + "
            f"assistant-open tail) hits a target drawn log2-uniform in [1024, {context_len} - {answers_cap}] tokens of "
            f"{model}'s tokenizer. Rows: the first {n_heldout} rows (v1's 100 held-out rows + {n_heldout_add} chain "
            f"rows) are held out, then the 1,280 v1 train rows + {n_add - n_heldout_add} chain rows, chain rows spread "
            "evenly in each block. The generator's gold answers are in the pin's chain_facts.json (not used in "
            f"training). Built by {cmd} (kvt/data/selfstudy_build.py + kvt/data/chain_gen.py).")
    head = (textwrap.fill(what, width=118, initial_indent="# ", subsequent_indent="# ", break_on_hyphens=False)
            + f'\n\ncontexts = {{ pin = "{name}", file = "contexts.jsonl" }}\n\n')
    fam = ("\n# The chain family: each row's instruction is its own generated question (the fill 'question'; the "
           "phrasings\n# are in [provenance.rules] chain_phrasings). Thinking off, like code / dialogue / web.\n"
           "[families.chain]\nthinking = false\ntemplates = [\n"
           '  { name = "question", text = "{question}" },\n]\n')
    return head + body + fam + "\n" + _prov_lines(prov)


def _build_added_chain(model: str, context_len: int, answers_cap: int, pin: str, *, n_add: int, n_heldout_add: int,
                       salt: str, cache_dir: Path | None = None, config_out: Path | None = None,
                       log: Callable[[str], None] = print) -> dict[str, Any]:
    """``pin`` = generic-selfstudy-v1's rows verbatim + ``n_add`` chain rows (:func:`chain_rows`): held-out block =
    v1's first 100 rows :func:`interleave`-d with the first ``n_heldout_add`` chain rows, then v1's 1,280 train rows
    with the rest (the copy family's layout). Writes ``data/<pin>/{contexts.jsonl, chain_facts.json, MANIFEST.json}``
    (+ the TOML)."""
    from kvt.config.load import load_prompts
    from kvt.data import chain_gen as CH
    from kvt.data.pool import haystack_candidates
    from kvt.models.chat import for_spec
    from kvt.models.thinking import prompt_row_thinking

    t0 = time.time()
    if not 0 < n_heldout_add < n_add:
        raise ValueError(f"--add-heldout {n_heldout_add} must lie in (0, --add-rows {n_add})")
    cfg = load_prompts(TEMPLATE_SET)
    spec, tok, fp = _tokenizer(model, cache_dir)
    check_base_tokenizer(cfg, spec, fp)
    fmt = for_spec(spec)
    thinking = {f: prompt_row_thinking(cfg.families[f].thinking, spec, None, None) for f in FAMILIES}
    thinking[CHAIN_FAMILY] = prompt_row_thinking(False, spec, None, None)
    fit = BudgetFit(tok, fmt, thinking, context_len, answers_cap)
    _man, base_sha, base = read_pin(cfg.contexts.pin, cfg.contexts.file)
    if len(base) <= N_HELDOUT:
        raise ValueError(f"{cfg.contexts.pin}: {len(base)} rows")
    cands, hinfo = haystack_candidates(LONG_UNITS_PIN, salt=salt, sides=COPY_SIDES,
                                       exclude_prompt_pins=CHAIN_EXCLUDE_PROMPT_PINS,
                                       exclude_pool_pins=COPY_EXCLUDE_POOL_PINS)
    log(f"[selfstudy] chain haystack candidates: {hinfo}")
    chain, side = chain_rows(cands, n_add, fit, salt, log)
    add = [r.pin_row() for r in chain]
    out = interleave(base[:N_HELDOUT], add[:n_heldout_add]) + interleave(base[N_HELDOUT:], add[n_heldout_add:])
    n_held = N_HELDOUT + n_heldout_add
    held_ids = {r["id"] for r in out[:n_held]}
    pos = {r["id"]: i for i, r in enumerate(out)}
    for s in side:
        s["position"], s["heldout"] = pos[s["id"]], s["id"] in held_ids
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out).encode("utf-8")
    side_bytes = (json.dumps(side, ensure_ascii=False, indent=0) + "\n").encode("utf-8")
    fams = (*FAMILIES, CHAIN_FAMILY)
    ntok: dict[str, list[int]] = {f: [] for f in fams}
    nuser: list[int] = []
    base_out = [r for r in out if r["family"] != CHAIN_FAMILY]
    for r, n_u in zip(base_out, base_user_tokens(cfg, fmt, tok, thinking, base_out), strict=True):
        nuser.append(n_u)
        ntok[r["family"]].append(n_u + fit.tail[r["family"]])
    ntok[CHAIN_FAMILY] = [r.prompt_tokens for r in chain]
    if max(nuser) > fit.budget or max(ntok[CHAIN_FAMILY]) > fit.budget:
        raise AssertionError("a v1 row's user turn or a chain row's whole prompt exceeds context_len - answers_cap")
    counts = chain_counts(side, held_ids)
    b = fit.budget
    n_rows = len(out)
    n_train = n_rows - n_held
    rules = dict(cfg.provenance.rules)
    rules.update({
        "rows": f"{n_rows:,} rows = generic-selfstudy-v1's {len(base):,} + {n_add} chain rows ({n_add / n_rows:.1%}); "
                f"held-out = the first {n_held} rows = v1's {N_HELDOUT} held-out rows + chain rows 0-"
                f"{n_heldout_add - 1} ({n_heldout_add / n_held:.1%} chain), train = the next {n_train:,} = v1's "
                f"{len(base) - N_HELDOUT:,} train rows + chain rows {n_heldout_add}-{n_add - 1} "
                f"({(n_add - n_heldout_add) / n_train:.1%} chain); in each block (b base + c chain rows, each in its "
                "own order) position i holds the next chain row iff floor((i + 1) c / (b + c)) > floor(i c / (b + c))",
        "base_rows": f"code / dialogue / web / puzzle / chat rows = generic-selfstudy-v1's {len(base):,} rows verbatim "
                     f"and in v1 order (pin generic-selfstudy-v1 contexts.jsonl sha256 {base_sha}; same ids, contexts, "
                     f"fill, templates); their own build rules (context_cap 7,500, max_prompt 8,192) are v1's; every v1 "
                     f"user turn <= {b:,} {spec.name} tokens (max {max(nuser):,}; whole prompt incl. the "
                     f"assistant-open tail max {max(max(ntok[f]) for f in FAMILIES):,})",
        "row_id": rules["row_id"] + "; chain rows: chain:<haystack uid>#0",
        "chain_length": f"row k's target whole prompt = round(2 ** (10 + (log2({b}) - 10) * u)) tokens, u = the first "
                        "draw of Random(int(sha256(salt \\0 'row' \\0 k))); the whole prompt (receiver head + context + "
                        "'\\n\\n' + question + assistant-open tail) is cut to <= the target (<= context_len - "
                        f"answers_cap = {b:,}); a target below question + lines + {CHAIN_MIN_HAY} haystack tokens is "
                        "raised to that",
        "chain_haystack": "one FineWeb-long document per row from pin generic-selfstudy-long-units-v1 "
                          f"(sha256 {hinfo['haystack_sha256'][:12]}...; side(s) {', '.join(COPY_SIDES)} only, never "
                          "the pool side, decontaminated as v1), minus every doc used by a web / retrieval / copy row "
                          "of " + ", ".join(CHAIN_EXCLUDE_PROMPT_PINS) + " and every part of the stage-1 pools "
                          + ", ".join(COPY_EXCLUDE_POOL_PINS) + f" ({hinfo['candidates']:,} candidates; "
                          "kvt.data.pool.haystack_candidates); candidates in sha256(salt \\0 'haystack' \\0 uid) "
                          "order, rows take docs in decreasing target order, each the first unused doc whose natural "
                          "length >= its haystack need + 64; the doc head is cut by the head_tokens rule",
        "chain_tasks": f"row k: style = {CH.STYLES}[k % 4], question mode = {CH.MODES}[(k // 4) % 10] (7 "
                       f"reverse : 3 forward in every style); the task from Random(sha256(salt \\0 'block' \\0 k)): a chain of {CH.HOPS[0]}-"
                       f"{CH.HOPS[1]} hops (names[0] holds a literal, names[i] copies names[i - 1]) + "
                       f"{CH.DISTRACTORS[0]}-{CH.DISTRACTORS[1]} distractor chains of {CH.DISTRACTOR_HOPS[0]}-"
                       f"{CH.DISTRACTOR_HOPS[1]} hops with other literals (the first starts from a one-character "
                       "look-alike of a chain name; in half the rows the second's literal is a one-character "
                       f"look-alike of the value); values {CH.VALUE_KINDS} (prose: no base64); names <prefix>_<2-4 "
                       "alnum> (one shared prefix in half the rows; shell: upper case in half), no name / value a "
                       "substring of another, never 'var'; reverse = list every name whose final value is the value "
                       "(gold = the chain's names in hop order, any order correct), forward = the value the chain's "
                       "last name ends up with (all hops)",
        "chain_insertion": "each assignment line at the haystack boundary (text start, paragraph start, sentence "
                           "start, end) nearest its own uniform fraction (second+ draws of the row rng; sorted when "
                           "ordered), on a line of its own; at a sentence start the line is broken there (the space "
                           "before it dropped). shell / python / yaml rows keep definition order (literal before its "
                           "copies, chains interleaved); prose rows are ordered or shuffled (50%)",
        "chain_checks": "every row re-derived from its final context alone (kvt.data.chain_gen.verify): every line "
                        "parsed by the row style's patterns, every chain / distractor name defined exactly once, the "
                        "set of names resolving to the value == the chain (reverse gold), the asked name resolves to "
                        "the value (forward gold), every distractor resolves to its own literal, the value occurs once, "
                        "ordered rows define every name before it is referenced; no banned phrase",
        "chain_salt": salt,
        "chain_thinking": "off (through the receiver's thinking rule: toggle = off)",
        "chain_phrasings": json.dumps(CH.PHRASINGS, sort_keys=True),
        "chain_banned": "no generated line or question contains " + ", ".join(repr(x) for x in CH.BANNED)
                        + " or 'var' in any case (no RULER template / VAR prefix / essay / noise text)",
        "chain_counts": json.dumps(counts, sort_keys=True),
        "chain_sidecar": "chain_facts.json: per chain row id, k, position, heldout, style, mode, ordered, target / "
                         "prompt / context / gold tokens, haystack uid + side, the inserted lines (text, char offset), "
                         "question, gold answer (the generator's; the stage-2 target is the receiver's own answer), "
                         "generator detail (names, value, distractor chains; not used in training)",
    })
    prov = {"context_cap": b, "max_prompt": b, "context_len": context_len, "answers_cap": answers_cap,
            "count_tokenizer": {"cut": f"{spec.tokenizer_id}@{spec.tokenizer_revision}", "fingerprint": fp,
                                "base_rows": "generic-selfstudy-v1's (cut Qwen/Qwen3-8B, pack Qwen/Qwen3-1.7B)"},
            "derived_from": {"builder": "kvt/data/selfstudy_build.py + kvt/data/chain_gen.py (python -m "
                                        "kvt.data.selfstudy_build build --add-family chain)",
                             "base_pin": TEMPLATE_SET, "base_sha256": base_sha, "long_units_pin": LONG_UNITS_PIN,
                             "long_units_sha256": hinfo["haystack_sha256"], "model": spec.name},
            "rules": dict(sorted(rules.items()))}
    base_dir = paths.hot(paths.data_rel(pin))
    write_bytes_atomic(base_dir / "contexts.jsonl", payload)
    write_bytes_atomic(base_dir / "chain_facts.json", side_bytes)
    st = {f: {"rows": len(ntok[f]), "heldout": sum(r["family"] == f for r in out[:n_held]),
              "prompt_tokens_p10_p50_p90_max": _q(ntok[f])} for f in fams}
    cmd = (f"python -m kvt.data.selfstudy_build build --model {model} --context-len {context_len} --answers-cap "
           f"{answers_cap} --length-rule budget --add-family chain --add-rows {n_add} --add-heldout {n_heldout_add} "
           f"--add-salt {salt} "
           f"--out-pin {pin}")
    write_json_atomic(base_dir / "MANIFEST.json", {
        "pin": pin, "files": [{"path": "contexts.jsonl", "size": len(payload), "sha256": sha256_bytes(payload)},
                              {"path": "chain_facts.json", "size": len(side_bytes),
                               "sha256": sha256_bytes(side_bytes)}],
        "source": cmd, "provenance": prov, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stats": {"rows": n_rows, "heldout": n_held, "train": n_train, "thinking": thinking, "per_family": st,
                  "chain": counts, "haystacks": hinfo, "built_seconds": round(time.time() - t0)}})
    if config_out is not None:
        config_out.write_text(config_toml_chain(pin, prov, model=spec.name, context_len=context_len,
                                                answers_cap=answers_cap, n_add=n_add, n_heldout_add=n_heldout_add,
                                                n_rows=n_rows, n_heldout=n_held, salt=salt))
    return {"pin": pin, "sha256": sha256_bytes(payload), "facts_sha256": sha256_bytes(side_bytes), "rows": n_rows,
            "heldout": n_held, "train": n_train, "per_family": st, "chain": counts, "seconds": round(time.time() - t0)}


# ------------------------------------------------------------------------------------------------- tasks family
TASKS_FAMILY = "tasks"
TASKS_SALT = "generic-tasks-v1"
TASKS_ROWS, TASKS_HELDOUT = 590, 45   # copy's size: 590 / 1,970 = 29.9%; held out 45 / 145, train 545 / 1,825
TASKS_SIDES = ("stream",)             # code / web / dialogue: the stream side of the long units pin
TASKS_CHAT_SIDES = ("selfstudy", "stream")   # chat: v1's unused self-study prefixes + the stream side (never pool)
TASKS_EXCLUDE_PROMPT_PINS = (*COPY_EXCLUDE_PROMPT_PINS, "generic-selfstudy-copy-qwen3-v1")
TASKS_EXCLUDE_POOL_PINS = COPY_EXCLUDE_POOL_PINS
TASKS_CARRY_PIN = "generic-selfstudy-copy-qwen3-v1"
CHAT_UNITS_PIN = "generic-selfstudy-chat-units-v1"
TASKS_MIN_DOC = 200                   # context tokens at least (a row needing fewer is not built from that doc)
TASKS_SCAN = 4000                     # candidate units tried per row at most
# Rows per (subtype, source) over the whole family (the judge's spec; 590 rows): the held-out block gets each
# subtype's largest-remainder share of n_heldout, each source within it likewise; train = the rest.
TASKS_SHARES: dict[str, dict[str, int]] = {
    "next": {"code": 25, "web": 25, "dialogue": 10, "chat": 10},
    "span": {"web": 20, "dialogue": 15, "code": 15},
    "kth": {"web": 30, "code": 25, "dialogue": 25, "chat": 10},
    "turn": {"dialogue": 35, "chat": 25},
    "order": {"web": 25, "code": 20, "dialogue": 15, "chat": 10},
    "count": {"code": 25, "dialogue": 25, "web": 20},
    "xref": {"code": 40, "dialogue": 20},
    "locate": {"code": 25, "dialogue": 15, "web": 10},
    "chatrecall": {"chat": 30},
    "carry": {"copy": 40},
}
TASKS_KINDS = {("count", "code"): ("term", "topids", "defs"), ("count", "dialogue"): ("term", "speakers"),
               ("count", "web"): ("term", "years"),
               ("xref", "code"): ("defof", "callers", "defof", "callers", "alias", "defof", "callers", "alias")}
TASKS_MIN_LOG2 = {("xref", "code"): 11.0, ("turn", "chat"): 11.0, ("chatrecall", "chat"): 11.0}  # >= 2,048 tokens
TASKS_Q_EST = {"order": 220, "count": 40, "span": 50}           # question tokens guessed before the first cut
POSITION_SUBTYPES = ("next", "span", "kth", "turn", "locate", "chatrecall")


def _largest_remainder(total: int, weights: Mapping[str, int]) -> dict[str, int]:
    s = sum(weights.values())
    raw = {k: total * w / s for k, w in weights.items()}
    out = {k: int(v) for k, v in raw.items()}
    order = sorted(weights, key=lambda k: (-(raw[k] - out[k]), list(weights).index(k)))
    for k in order[: total - sum(out.values())]:
        out[k] += 1
    return out


def _round_robin(counts: Mapping[tuple[str, str], int]) -> list[tuple[str, str]]:
    """``counts`` spread evenly: position i takes the pair with the largest deficit c (i + 1) / n - taken."""
    n = sum(counts.values())
    taken = dict.fromkeys(counts, 0)
    keys = list(counts)
    out = []
    for i in range(n):
        k = max(keys, key=lambda x: (counts[x] * (i + 1) / n - taken[x], -keys.index(x)))
        taken[k] += 1
        out.append(k)
    return out


def tasks_schedule(n_add: int, n_held: int) -> list[dict[str, Any]]:
    """Row k's (subtype, source, kind, clause, absent): held-out rows 0..n_held - 1, then train rows; shares of
    :data:`TASKS_SHARES` scaled to ``n_add`` (exact at 590), held-out by largest remainder per subtype and per source;
    within a block a weighted round-robin. Kinds of count / xref rows cycle per (subtype, source); quoted subtypes
    (next, kth, order, who-said xref) carry the optional absent clause on local indices j % 10 in {2, 5, 8} and are
    absent at j % 10 == 5 (10%)."""
    tot_sub = _largest_remainder(n_add, {s: sum(v.values()) for s, v in TASKS_SHARES.items()})
    held_sub = _largest_remainder(n_held, tot_sub)
    blocks = []
    for blk in ("held", "train"):
        counts: dict[tuple[str, str], int] = {}
        for s, srcs in TASKS_SHARES.items():
            tot = _largest_remainder(tot_sub[s], srcs)
            held = _largest_remainder(held_sub[s], tot)
            for src in srcs:
                c = held[src] if blk == "held" else tot[src] - held[src]
                if c:
                    counts[(s, src)] = c
        blocks += _round_robin(counts)
    local: Counter[tuple[str, str]] = Counter()
    quoted: Counter[str] = Counter()
    out = []
    for k, (s, src) in enumerate(blocks):
        kinds = TASKS_KINDS.get((s, src))
        kind = kinds[local[(s, src)] % len(kinds)] if kinds else None
        local[(s, src)] += 1
        q = s in ("next", "kth", "order") or (s == "xref" and src == "dialogue")
        j = quoted[s]
        if q:
            quoted[s] += 1
        out.append({"k": k, "subtype": s, "source": src, "kind": kind, "heldout": k < n_held,
                    "clause": q and j % 10 in (2, 5, 8), "absent": q and j % 10 == 5})
    return out


def _chat_convs(fit: BudgetFit, exclude: set[str], salt: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The chat conversation candidates: pin CHAT_UNITS_PIN rows on TASKS_CHAT_SIDES minus ``exclude`` (v1's chat
    units), each with ``plain`` = its plain transcript (:func:`kvt.data.tasks_gen.plain_conversation`, golds only; a
    unit that cannot be rendered cleanly is dropped and counted) and ``messages`` = its real turns (user prompt and
    assistant answer stripped as in the transcript, the answer's reasoning kept: kvt.data.chatunits), in sha256(salt
    \\0 chat \\0 uid) order."""
    from kvt.data import tasks_gen as TG

    man, sha, rows = read_pin(CHAT_UNITS_PIN)
    us, unclean = [], []
    for r in rows:
        if r["side"] not in TASKS_CHAT_SIDES or r["uid"] in exclude:
            continue
        plain = TG.plain_conversation(r["text"], stored_format(CHAT_UNITS_PIN))
        if plain is None:
            unclean.append(r["uid"])
            continue
        u, a = parse_stored(CHAT_UNITS_PIN, r["text"])
        msgs = [{"role": "user", "content": u.content.strip()},
                {"role": "assistant", "content": a.content.strip(), "reasoning": a.reasoning}]
        if TG.chat_messages(plain) != [{"role": m["role"], "content": m["content"]} for m in msgs]:
            raise AssertionError(f"chat unit {r['uid']}: its messages differ from its plain transcript")
        us.append({**r, "plain": plain, "messages": msgs})
    us.sort(key=lambda r: _hs(salt, "chat", r["uid"]))
    return us, {"chat_units_pin": CHAT_UNITS_PIN, "chat_units_sha256": sha, "candidates": len(us),
                "excluded_v1": len(exclude), "dropped_not_plain": len(unclean),
                "sides": dict(Counter(r["side"] for r in us))}


def special_token_rows(tok: Any, texts: Mapping[str, str]) -> dict[str, list[int]]:
    """Per row id: the ids of the receiver tokenizer's special / added tokens (``all_special_ids`` = the stage-2
    loader's check in kvt.data.examples, plus every added-vocabulary id such as Qwen3's ``<think>``) that the row's
    text encodes to (``add_special_tokens=False``); only rows with at least one are returned."""
    from kvt.data.fastbuild import pmap
    from kvt.models.chat import encode

    special = {int(i) for i in getattr(tok, "all_special_ids", ()) or ()}
    get_added = getattr(tok, "get_added_vocab", None)
    if callable(get_added):
        special |= {int(i) for i in get_added().values()}
    hits = pmap(lambda t: [i for i in encode(tok, t) if i in special], list(texts.values()))   # forked workers
    return {rid: hit for rid, hit in zip(texts, hits, strict=True) if hit}


def mrcr_whole_bins(window: int) -> int:
    """The highest MRCR bin whose conversations fit the receiver's window entirely (bin b = 4k * 2^b .. 4k * 2^(b+1)
    tokens): their whole histories are decontaminated, longer ones by their user requests only (F11: Qwen3's 32,768
    window -> bins 0-2, the rule of the v2 build)."""
    b = -1
    while b < 7 and 4096 * 2 ** (b + 2) <= window:
        b += 1
    return b


def _mrcr_ngrams(window: int) -> Any:
    """Word 13-gram hashes (kvt.data.longdoc.ngram_hashes) of the MRCR eval items: every user request (the asks and
    the histories' user turns) of the 240 picked items, plus every message of the items whose conversation fits the
    receiver's ``window`` (:func:`mrcr_whole_bins`)."""
    import numpy as np

    from kvt.config.load import load_globals
    from kvt.data.fastbuild import pmap
    from kvt.data.longdoc import ngram_hashes
    from kvt.evals.benches.longctx import MrcrBench

    recs = MrcrBench(name="mrcr")._load_eval(load_globals())
    whole = mrcr_whole_bins(window)
    texts = []
    for r in recs:
        texts.append(str(r.fields["ask"]))
        texts += [m.content for m in r.history if int(r.meta["bin"]) <= whole or m.role == "user"]
    parts = pmap(ngram_hashes, texts)                 # forked workers (fast builds)
    return np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.uint64), len(recs)


def _locomo_ngrams() -> Any:
    """Word 13-gram hashes of every LoCoMo conversation (pin eval-locomo-v1: every turn, caption and QA; LoCoMo is
    never training data, 2026-10-24) and the number of conversations."""
    import numpy as np

    from kvt.data.longdoc import ngram_hashes
    from kvt.evals.benches.locomo import conversations_text

    convs = conversations_text()
    return np.unique(np.concatenate([ngram_hashes(t) for _, t in convs])), len(convs)


def _eval_prompt_ngrams(n: int = 8) -> tuple[set[tuple[str, ...]], dict[str, int]]:
    """Word n-grams of every eval prompt string: every string value of configs/evals/*.toml, every RULER question
    (4k file of the eval-longctx pin), every MRCR ask of the eval set and every LoCoMo question (eval-locomo-v1)."""
    import tomllib

    from kvt.config.load import load_globals
    from kvt.evals.benches.longctx import RULER_DIR, MrcrBench, pin_file

    texts: list[str] = []

    def walk(x: Any) -> None:
        if isinstance(x, str):
            texts.append(x)
        elif isinstance(x, Mapping):
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    n_cfg = 0
    for f in sorted((paths.configs_dir() / "evals").glob("*.toml")):
        walk(tomllib.loads(f.read_text()))
    n_cfg = len(texts)
    import pyarrow.parquet as pq

    qs = pq.read_table(pin_file(f"{RULER_DIR}/4096/test-00000-of-00001.parquet"), columns=["question"]).to_pylist()
    texts += sorted({str(r["question"]) for r in qs})
    n_ruler = len(texts) - n_cfg
    texts += [str(r.fields["ask"]) for r in MrcrBench(name="mrcr")._load_eval(load_globals())]
    n_mrcr = len(texts) - n_cfg - n_ruler
    from kvt.evals.benches.locomo import LocomoBench

    texts += [str(r.fields["question"]) for r in LocomoBench(name="locomo")._load_eval(load_globals())]
    out: set[tuple[str, ...]] = set()
    for t in texts:
        w = re.findall(r"[a-z0-9']+", t.lower())
        out |= {tuple(w[i:i + n]) for i in range(len(w) - n + 1)}
    return out, {"config_strings": n_cfg, "ruler_questions": n_ruler, "mrcr_asks": n_mrcr,
                 "locomo_questions": len(texts) - n_cfg - n_ruler - n_mrcr}


def tasks_rows(docs: Mapping[str, Sequence[Doc]], convs: Sequence[Mapping[str, Any]], carry: Sequence[dict[str, Any]],
               n_add: int, n_held: int, fit: BudgetFit, salt: str, *, mrcr: Any = None,
               log: Callable[[str], None] = print) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    """``n_add`` rows of the tasks family in k order: (pin rows, sidecar records, counts). ``docs`` = the candidate
    documents per source (:class:`Doc`: a repo's files / a FineWeb doc / a meeting's segments), in salted order; ``convs`` = the chat
    conversation units in salted order; ``carry`` = copy's table / log rows to carry (pin row + facts, in carry order).

    Row k: ``rng = Random(sha256(salt \\0 row \\0 k))``; first draw u -> whole-prompt target ``round(2 ** (10 + 3u))``
    (``2 ** (11 + 2u)`` for xref-code / turn-chat / chatrecall), capped at L - A; second draw v -> the anchor position:
    u_pos = (rank + v) / N over the block's N position-bearing rows (rank = sha256(salt \\0 pos \\0 k) order: a
    stratified uniform), else v. Code / web / dialogue rows take the first unused doc (salted order) whose natural
    length >= need + 64, cut by head_cut so the whole prompt (question included) is <= the target, the generator run
    on the cut (Random(sha256(salt \\0 gen \\0 k))); None -> the next unused doc. Chat rows pack whole conversations
    up to the target; the row stores their real turns (``messages``, empty ``context``: the receiver renders them in
    its own chat format) and the generator / verifier run on their plain transcript (sidecar ``plain``)."""
    import math
    import random

    from kvt.data import copy_gen as CG
    from kvt.data import tasks_gen as TG

    F = TASKS_FAMILY
    sched = tasks_schedule(n_add, n_held)
    for blk in (True, False):     # stratified anchor positions per block
        pb = [s for s in sched if s["heldout"] == blk and (s["subtype"] in POSITION_SUBTYPES
                                                            or (s["subtype"] == "xref" and s["source"] == "dialogue"))]
        for rank, s in enumerate(sorted(pb, key=lambda s: _hs(salt, "pos", str(s["k"])))):
            s["pos_rank"], s["pos_n"] = rank, len(pb)
    known: dict[str, tuple[int, bool]] = {}
    used: set[str] = set()
    conv_tok: dict[str, int] = {}
    mrcr_hit: set[str] = set()
    mrcr_ok: set[str] = set()
    rows, side = [], []
    fails: Counter[str] = Counter()
    carry_it = iter(carry)
    t0 = time.time()

    def unit_id(src: str, d: Doc) -> str:
        return f"code:{d.uid}" if src == "code" else d.uid

    def clean_conv(c: Mapping[str, Any]) -> bool:
        if mrcr is None or c["uid"] in mrcr_ok:
            return True
        if c["uid"] in mrcr_hit:
            return False
        import numpy as np

        from kvt.data.longdoc import ngram_hashes

        text = "\n\n".join(t for m in c["messages"] for t in (m["content"], m.get("reasoning", "")) if t)
        hit = bool(np.isin(ngram_hashes(text), mrcr).any())
        (mrcr_hit if hit else mrcr_ok).add(c["uid"])
        return not hit

    for s in sched:
        k, sub, src = s["k"], s["subtype"], s["source"]
        if sub == "carry":
            r, facts = next(carry_it)
            rid = f"{F}:carry:{r['id'].split(':', 1)[1]}"
            rows.append({"id": rid, "family": F, "context": r["context"], "fill": dict(r["fill"])})
            n_prompt = fit.prompt_tokens(F, r["context"], r["fill"]["question"])
            side.append({"id": rid, "k": k, "subtype": "carry", "source": "copy", "kind": facts["subtype"],
                         "heldout": s["heldout"], "copy_id": r["id"], "prompt_tokens": n_prompt,
                         "context_tokens": facts["context_tokens"], "gold_tokens": facts["gold_tokens"],
                         "target_tokens": facts["target_tokens"], "units": [facts["haystack"]["uid"]],
                         "question": facts["question"], "gold": facts["gold"], "detail": facts["detail"],
                         "copy_facts": facts, "pos": None, "absent": False, "quoted": False, "lookalike_after": None})
            continue
        rng = random.Random(int(_hs(salt, "row", str(k)), 16))
        u, v = rng.random(), rng.random()
        lo = TASKS_MIN_LOG2.get((sub, src), 10.0)
        target = min(fit.budget, int(round(2 ** (lo + (math.log2(fit.budget) - lo) * u))))
        u_pos = (s["pos_rank"] + v) / s["pos_n"] if "pos_rank" in s else v
        seed = int(_hs(salt, "gen", str(k)), 16)
        opts: dict[str, Any] = {}
        if s["kind"] is not None:
            opts["kind"] = s["kind"]
        if sub in ("next", "kth", "order") or (sub == "xref" and src == "dialogue"):
            opts.update(absent=s["absent"], clause=s["clause"])
        got = None
        tried = 0
        if src != "chat":
            for d in docs[src]:
                uid = unit_id(src, d)
                if uid in used:
                    continue
                tried += 1
                if tried > TASKS_SCAN:
                    break
                text = d.text()
                q_tok = TASKS_Q_EST.get(sub, 60)
                r_ = _realise_doc(fit, F, sub, src, text, target, seed, u_pos, q_tok, opts, known, uid)
                if r_ is None:
                    fails[f"{sub}/{src}"] += 1
                    continue
                got = (uid, [uid], r_, None)
                break
        else:
            got = _realise_chat(fit, F, sub, convs, used, conv_tok, clean_conv, target, seed, u_pos, opts,
                                random.Random(int(_hs(salt, "pack", str(k)), 16)), fails)
        if got is None:
            raise RuntimeError(f"tasks row {k} ({sub}/{src}, target {target}): no unit yields a task "
                               f"({tried} tried; fails so far {dict(fails)})")
        uid, units, (ctx, task, n_prompt), msgs = got
        used.update(units)
        bad = TG.verify(ctx, task)
        if bad:
            raise AssertionError(f"tasks row {k} ({sub}/{src}): {bad}")
        rid = f"{F}:{sub}:{uid}#0"
        if msgs is None:
            rows.append({"id": rid, "family": F, "context": ctx, "fill": {"question": task.question}})
        else:            # a chat row: real prior turns (decision 6b); the transcript stays in the sidecar
            rows.append({"id": rid, "family": F, "context": "", "fill": {"question": task.question},
                         "messages": msgs})
        side.append({"id": rid, "k": k, "subtype": sub, "source": src, "kind": task.detail.get("kind", s["kind"]),
                     "heldout": s["heldout"], "target_tokens": target, "prompt_tokens": n_prompt,
                     "context_tokens": fit.count(ctx) if msgs is None else fit.history_tokens(F, msgs),
                     **({} if msgs is None else {"plain": ctx}), "gold_tokens": fit.count(task.gold), "units": units,
                     "question": task.question, "gold": task.gold, "detail": task.detail, "pos": task.pos,
                     "u_pos": round(u_pos, 4), "absent": task.absent, "quoted": task.quoted,
                     "lookalike_after": task.lookalike_after})
        if (k + 1) % 25 == 0:
            log(f"[selfstudy] tasks: {k + 1}/{len(sched)} rows ({time.time() - t0:.0f}s)")
    bad_c = [s_["id"] for s_ in side if s_["subtype"] == "carry"
             and CG.verify(rows[s_["k"]]["context"], CG.CopyTask(s_["kind"], [b["text"] for b in s_["copy_facts"]
                                                                               ["blocks"]], s_["question"],
                                                                 s_["gold"], detail=s_["detail"]))]
    if bad_c:
        raise AssertionError(f"carried copy rows fail copy_gen.verify: {bad_c[:5]}")
    info = {"failed_attempts": dict(sorted(fails.items())), "doc_candidates_measured": len(known),
            "chat_convs_tokenised": len(conv_tok), "mrcr_checked": len(mrcr_ok) + len(mrcr_hit),
            "mrcr_dropped": len(mrcr_hit), "units_used": len(used)}
    return rows, side, info


def _realise_doc(fit: BudgetFit, F: str, sub: str, src: str, text: str, target: int, seed: int, u_pos: float,
                 q_tok: int, opts: Mapping[str, Any], known: dict[str, tuple[int, bool]], uid: str
                 ) -> tuple[str, Any, int] | None:
    """(context, task, whole-prompt tokens) of one row on one document, or None (too short / no task)."""
    import random

    from kvt.data import tasks_gen as TG

    for _attempt in range(5):
        ph = " ".join(["word"] * q_tok)
        need = target - fit.prompt_tokens(F, "", ph)
        if need < TASKS_MIN_DOC:
            return None
        want = need + 64
        got = known.get(uid)
        if got is None or (not got[1] and got[0] < want):
            got = known[uid] = natural_tokens(fit, text, want)
        if got[0] < want:
            return None
        pref = text if got[1] else text[: 6 * want]
        cut = head_cut(fit.tok, pref, need, lambda c, ph=ph: fit.prompt_tokens(F, c, ph) <= target).rstrip()
        t = TG.generate(sub, random.Random(seed), cut, src, u_pos, fit.count, **opts)
        if t is None:
            return None
        n = fit.prompt_tokens(F, cut, t.question)
        if n <= target:
            return cut, t, n
        q_tok = fit.count(t.question) + 4
    return None


def _realise_chat(fit: BudgetFit, F: str, sub: str, convs: Sequence[Mapping[str, Any]], used: set[str],
                  conv_tok: dict[str, int], clean: Callable[[Mapping[str, Any]], bool], target: int, seed: int,
                  u_pos: float, opts: Mapping[str, Any], prng: Any, fails: Counter[str]
                  ) -> tuple[str, list[str], tuple[str, Any, int], list[dict[str, str]]] | None:
    """A chat row: whole conversations packed (salted order, unused, MRCR-clean) while their tokens (as the receiver
    renders them as prior turns) fit the target (at most 8; turn / chatrecall: at least 3, each at most a third of the
    budget; chatrecall: at least 2 of one AM category), shuffled by ``prng``; the generator runs on their plain
    transcripts joined by a blank line, the row's whole prompt = their real turns + the question as a new user turn
    (:meth:`BudgetFit.chat_prompt_tokens`). Up to 20 packings (each skipping the previous packing's first
    conversation). Returns (first uid, uids, (transcript, task, prompt tokens), the real turns)."""
    import random

    from kvt.data import tasks_gen as TG

    n_min = 3 if sub in ("turn", "chatrecall") else 1
    skip: set[str] = set()
    for _attempt in range(20):
        ph = " ".join(["word"] * 60)
        budget = target - fit.prompt_tokens(F, "", ph) - 16
        chosen: list[Mapping[str, Any]] = []
        tot, cat0, scanned = 0, None, 0
        for c in convs:
            if c["uid"] in used or c["uid"] in skip:
                continue
            scanned += 1
            if scanned > TASKS_SCAN:
                break
            if c["uid"] not in conv_tok:
                conv_tok[c["uid"]] = fit.history_tokens(F, c["messages"])
            n = conv_tok[c["uid"]] + 1
            if tot + n > budget or n > budget / n_min or not clean(c):
                continue
            if sub == "chatrecall":
                if cat0 is None:
                    cat0 = c["category"]
                same = sum(x["category"] == cat0 for x in chosen)
                if c["category"] != cat0 and same < 2 and len(chosen) - same >= 2:
                    continue
            chosen.append(c)
            tot += n
            same = sum(x["category"] == cat0 for x in chosen) if sub == "chatrecall" else 99
            if len(chosen) >= 8 or (tot >= 0.85 * budget and len(chosen) >= n_min and same >= 2):
                break
        if not chosen:
            return None
        skip.add(chosen[0]["uid"])
        if len(chosen) < n_min or (sub == "chatrecall" and sum(x["category"] == cat0 for x in chosen) < 2):
            fails[f"{sub}/chat-pack"] += 1
            continue
        order = list(chosen)
        prng.shuffle(order)
        while order:
            ctx = TG.CHAT_SEP.join(c["plain"] for c in order)
            o = dict(opts)
            if sub == "chatrecall":
                o["categories"] = [c["category"] for c in order]
            t = TG.generate(sub, random.Random(seed), ctx, "chat", u_pos, fit.count, **o)
            if t is None:
                break
            msgs = [m for c in order for m in c["messages"]]
            if TG.chat_messages(ctx) != [{"role": m["role"], "content": m["content"]} for m in msgs]:
                raise AssertionError("chat row: the packed transcript's messages differ from the stored turns")
            n_p = fit.chat_prompt_tokens(F, msgs, t.question)
            if n_p <= target:
                return order[0]["uid"], [c["uid"] for c in order], (ctx, t, n_p), msgs
            order = order[:-1]
        fails[f"{sub}/chat"] += 1
    return None


def tasks_counts(side: Sequence[Mapping[str, Any]]) -> tuple[dict[str, Any], list[str]]:
    """(the provenance's tasks_counts, gate failures): rows by subtype x source, token quantiles per subtype, the
    relative-position decile histogram, look-alike-after / absent / near-duplicate shares."""
    out: dict[str, Any] = {"rows_by_subtype_source": {}, "tokens": {}}
    subs = sorted({s["subtype"] for s in side}, key=lambda x: list(TASKS_SHARES).index(x))
    for st in subs:
        rs = [s for s in side if s["subtype"] == st]
        out["rows_by_subtype_source"][st] = {"rows": len(rs), "heldout": sum(s["heldout"] for s in rs),
                                             **dict(Counter(s["source"] for s in rs))}
        kinds = Counter(str(s["kind"]) for s in rs if s.get("kind"))
        if kinds:
            out["rows_by_subtype_source"][st]["kinds"] = dict(kinds)
        out["tokens"][st] = {"prompt_p10_p50_p90_max": _q([s["prompt_tokens"] for s in rs]),
                             "context_p10_p50_p90_max": _q([s["context_tokens"] for s in rs]),
                             "gold_p10_p50_p90_max": _q([s["gold_tokens"] for s in rs])}
    pb = [s for s in side if s["pos"] is not None and (s["subtype"] in POSITION_SUBTYPES or s["subtype"] == "xref")]
    dec = Counter(min(9, int(s["pos"] * 10)) for s in pb)
    out["position_deciles"] = {"rows": len(pb), "share": [round(dec[i] / max(1, len(pb)), 3) for i in range(10)]}
    la = [s for s in side if s["subtype"] in ("kth", "chatrecall") and not s["absent"]]
    out["lookalike_after_share"] = round(sum(bool(s["lookalike_after"]) for s in la) / max(1, len(la)), 3)
    qa = [s for s in side if s["subtype"] in ("next", "kth", "order")
          or (s["subtype"] == "xref" and s["source"] == "dialogue")]
    out["absent_share"] = round(sum(s["absent"] for s in qa) / max(1, len(qa)), 3)
    nx = [s for s in side if s["subtype"] == "next" and not s["absent"]]
    out["next_lookalike_anchor_share"] = round(sum(bool(s["detail"].get("lookalike")) for s in nx) / max(1, len(nx)), 3)
    out["prompt_tokens_by_octave"] = {f"{2 ** e}-{2 ** (e + 1)}": sum(2 ** e <= s["prompt_tokens"] < 2 ** (e + 1)
                                                                      for s in side) for e in range(9, 14)}
    fail = []
    if pb and not all(0.07 <= x <= 0.13 for x in out["position_deciles"]["share"]):
        fail.append(f"position deciles outside 7-13%: {out['position_deciles']['share']}")
    if la and out["lookalike_after_share"] < 0.6:
        fail.append(f"kth / chatrecall look-alike-after share {out['lookalike_after_share']} < 0.6")
    if qa and not 0.08 <= out["absent_share"] <= 0.12:
        fail.append(f"absent share {out['absent_share']} outside 8-12%")
    return out, fail


def config_toml_tasks(name: str, prov: Mapping[str, Any], *, model: str, context_len: int, answers_cap: int,
                      n_add: int, n_heldout_add: int, n_rows: int, n_heldout: int, salt: str,
                      root: Path | None = None) -> str:
    """``configs/prompts/<name>.toml`` of a v1 + tasks set: v1's families / templates / assign / assemble verbatim plus
    the tasks family (one template ``{question}``), and the provenance."""
    src = ((root or paths.configs_dir()) / "prompts" / f"{TEMPLATE_SET}.toml").read_text()
    i, j = src.index("# Row r of family f gets template"), src.index("# How the contexts were BUILT")
    body = src[i:j].rstrip() + "\n"
    gates = " --report-gates" if "REPORTED" in str(prov["rules"].get("tasks_gates", "")) else ""
    cmd = (f"python -m kvt.data.selfstudy_build build --model {model} --context-len {context_len} --answers-cap "
           f"{answers_cap} --length-rule budget --add-family tasks --add-rows {n_add} --add-heldout {n_heldout_add} "
           f"--add-salt {salt}{gates} --out-pin {name}")
    what = (f"{name}: generic-selfstudy-v1's 1,380 rows verbatim (same ids, contexts, instructions) plus a 6th family "
            f"'tasks' of {n_add} rows ({n_add / n_rows:.0%} of the set): questions whose answer depends on one "
            "located detail of an ORDINARY document of the stage-1 source families (code repos, MeetingBank meetings, "
            "FineWeb pages, AM-Qwen3 conversations as real chat turns; nothing inserted): the line / sentence next to "
            "a quoted anchor, "
            "a whole paragraph or def, the k-th occurrence of a recurring term, a speaker's / my k-th turn, which "
            "quote comes first, counts and enumerations, definitions / callers / aliases / who-said, file + scope / "
            "turn / paragraph of a quote, the reply to my k-th request of a kind, plus 40 of copy's table / log rows "
            "verbatim (subtypes in [provenance.rules] tasks_*). Each generated row's whole prompt (receiver "
            f"{model}'s chat head + context + question + assistant-open tail) hits a target drawn log2-uniform in "
            f"[1024 (2048 for multi-file / multi-turn rows), {context_len} - {answers_cap}] tokens of {model}'s "
            f"tokenizer. Rows: the first {n_heldout} rows (v1's 100 held-out rows + {n_heldout_add} tasks rows) are "
            f"held out, then the 1,280 v1 train rows + {n_add - n_heldout_add} tasks rows, tasks rows spread evenly "
            f"in each block. Gold answers are in the pin's tasks_facts.json (not used in training). Built by {cmd} "
            "(kvt/data/selfstudy_build.py + kvt/data/tasks_gen.py).")
    head = (textwrap.fill(what, width=118, initial_indent="# ", subsequent_indent="# ", break_on_hyphens=False)
            + f'\n\ncontexts = {{ pin = "{name}", file = "contexts.jsonl" }}\n\n')
    fam = ("\n# The tasks family: each row's instruction is its own generated question (the fill 'question'; the "
           "phrasing\n# templates per subtype are in [provenance.rules] tasks_phrasings). Thinking off, like code / "
           "dialogue / web.\n[families.tasks]\nthinking = false\ntemplates = [\n"
           '  { name = "question", text = "{question}" },\n]\n')
    return head + body + fam + "\n" + _prov_lines(prov)


def _carry_rows(n_held: int, n_train: int) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], str, str]:
    """Copy's first table / log rows (copy order) of its held-out block (n_held: table, table, log, ... by the
    TASKS ratio 21 table : 19 log) and of its train block: (pin row, facts) pairs, held-out first."""
    man, sha, rows = read_pin(TASKS_CARRY_PIN, "contexts.jsonl")
    facts = json.loads(bytes(read_bytes(paths.hot(paths.data_rel(TASKS_CARRY_PIN)) / "copy_facts.json")))
    fby = {f["id"]: f for f in facts}
    out = []
    for blk, n in ((True, n_held), (False, n_train)):
        want = _largest_remainder(n, {"table": 21, "log": 19})
        got: Counter[str] = Counter()
        for r in rows:
            f = fby.get(r["id"])
            if f is None or f["heldout"] != blk or f["subtype"] not in want or got[f["subtype"]] >= want[f["subtype"]]:
                continue
            got[f["subtype"]] += 1
            out.append((r, f))
        if sum(got.values()) != n:
            raise RuntimeError(f"{TASKS_CARRY_PIN}: only {dict(got)} table / log rows in the "
                               f"{'held-out' if blk else 'train'} block")
    return out, sha, hashlib.sha256(json.dumps(facts, sort_keys=True).encode()).hexdigest()


def _build_added_tasks(model: str, context_len: int, answers_cap: int, pin: str, *, n_add: int, n_heldout_add: int,
                       salt: str, cache_dir: Path | None = None, config_out: Path | None = None,
                       log: Callable[[str], None] = print, check_evals: bool = True,
                       gates: bool = True) -> dict[str, Any]:
    """``pin`` = generic-selfstudy-v1's rows verbatim + ``n_add`` tasks rows (:func:`tasks_rows`): held-out block =
    v1's first 100 rows :func:`interleave`-d with tasks rows 0..n_heldout_add - 1, then v1's 1,280 train rows with the
    rest. Writes ``data/<pin>/{contexts.jsonl, tasks_facts.json, MANIFEST.json}`` (+ the TOML). The build refuses
    when a gate fails (:func:`tasks_counts`), a question holds a banned phrase, a phrasing shares a word 8-gram with
    an eval prompt string, or a used chat conversation shares a word 13-gram with the MRCR eval items
    (``check_evals=False``: the last two checks are skipped, for fixture builds without the eval data pin;
    ``gates=False``: the statistical gates are reported, not enforced, for fixture builds of a few dozen rows)."""
    from kvt.config.load import load_prompts
    from kvt.data import tasks_gen as TG
    from kvt.data.pool import haystack_candidates
    from kvt.data.prompts import assemble
    from kvt.models.chat import for_spec
    from kvt.models.thinking import prompt_row_thinking

    t0 = time.time()
    if not 0 < n_heldout_add < n_add:
        raise ValueError(f"--add-heldout {n_heldout_add} must lie in (0, --add-rows {n_add})")
    cfg = load_prompts(TEMPLATE_SET)
    spec, tok, fp = _tokenizer(model, cache_dir)
    check_base_tokenizer(cfg, spec, fp)
    fmt = for_spec(spec)
    thinking = {f: prompt_row_thinking(cfg.families[f].thinking, spec, None, None) for f in FAMILIES}
    thinking[TASKS_FAMILY] = prompt_row_thinking(False, spec, None, None)
    fit = BudgetFit(tok, fmt, thinking, context_len, answers_cap)
    _man, base_sha, base = read_pin(cfg.contexts.pin, cfg.contexts.file)
    ngram_info: dict[str, Any] = {}
    mrcr = None
    if check_evals:
        ev, ngram_info = _eval_prompt_ngrams(8)
        hit = sorted(" ".join(g) for g in TG.phrasing_ngrams(8) & ev)
        if hit:
            raise AssertionError(f"tasks phrasings share word 8-grams with eval prompt strings: {hit[:5]}")
        from kvt.config.load import load_globals
        from kvt.evals.lengths import model_window

        window = model_window(spec, load_globals())
        mrcr, n_items = _mrcr_ngrams(window)
        ngram_info.update(mrcr_items=n_items, mrcr_13grams=int(len(mrcr)), mrcr_window=window,
                          mrcr_whole_bins=mrcr_whole_bins(window))
        import numpy as np

        loc, n_conv = _locomo_ngrams()        # LoCoMo (2026-10-24): the same 13-gram check as MRCR, whole conversations
        mrcr = np.unique(np.concatenate([mrcr, loc]))
        ngram_info.update(locomo_conversations=n_conv, locomo_13grams=int(len(loc)))
        log(f"[selfstudy] tasks: eval 8-gram check passed ({ngram_info})")
    sched = tasks_schedule(n_add, n_heldout_add)
    n_carry_held = sum(s["subtype"] == "carry" and s["heldout"] for s in sched)
    n_carry = sum(s["subtype"] == "carry" for s in sched)
    carry, carry_sha, carry_facts_sha = _carry_rows(n_carry_held, n_carry - n_carry_held)
    cands, hinfo = haystack_candidates(LONG_UNITS_PIN, salt=salt, sides=TASKS_SIDES,
                                       exclude_prompt_pins=TASKS_EXCLUDE_PROMPT_PINS,
                                       exclude_pool_pins=TASKS_EXCLUDE_POOL_PINS, keys=("code", "web", "dialogue"))
    log(f"[selfstudy] tasks candidates: {hinfo}")
    docs: dict[str, list[Doc]] = {f: long_docs(f, [c for c in cands if c["key"] == f]) for f in LONG_FAMILIES}
    del cands
    v1_chat = {r["id"].split(":", 1)[1].rsplit("#", 1)[0] for r in base if r["family"] == "chat"}
    convs, cinfo = _chat_convs(fit, v1_chat, salt)
    log(f"[selfstudy] tasks chat conversations: {cinfo}")
    trows, side, rinfo = tasks_rows(docs, convs, carry, n_add, n_heldout_add, fit, salt, mrcr=mrcr, log=log)
    bad_q = [(s["id"], TG.banned_in(s["question"])) for s in side if TG.banned_in(s["question"])]
    if bad_q:
        raise AssertionError(f"banned phrases in tasks questions: {bad_q[:5]}")
    counts, gate_fail = tasks_counts(side)
    counts.update(build=rinfo, haystacks=hinfo, chat=cinfo, eval_ngrams=ngram_info)
    counts["gate_failures"] = gate_fail
    if gate_fail and gates:
        raise AssertionError("tasks build gates failed: " + "; ".join(gate_fail))
    out = interleave(base[:N_HELDOUT], trows[:n_heldout_add]) + interleave(base[N_HELDOUT:], trows[n_heldout_add:])
    user_texts = {}
    for r in out:     # the stage-2 loader's texts (kvt.data.examples): v1 rows assembled, tasks rows ctx + question
        if "messages" in r:          # a chat row: every message's content and reasoning + the question
            user_texts[r["id"]] = "\n\n".join([*(t for m in r["messages"] for t in (m["content"],
                                                                                      m.get("reasoning", "")) if t),
                                                r["fill"]["question"]])
        elif r["family"] == TASKS_FAMILY:
            user_texts[r["id"]] = user_text(TASKS_FAMILY, r["context"], r["fill"]["question"])
        else:
            a = assemble(cfg, r)
            user_texts[r["id"]] = a.context + a.instruction
    hit = special_token_rows(tok, user_texts)
    if hit:
        raise AssertionError(f"{len(hit)} rows encode to special / added tokens of the {spec.name} tokenizer (chat "
                             f"markup as text): {sorted(hit)[:5]}")
    n_held = N_HELDOUT + n_heldout_add
    pos = {r["id"]: i for i, r in enumerate(out)}
    for s in side:
        s["position"] = pos[s["id"]]
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out).encode("utf-8")
    side_bytes = (json.dumps(side, ensure_ascii=False, indent=0) + "\n").encode("utf-8")
    fams = (*FAMILIES, TASKS_FAMILY)
    ntok: dict[str, list[int]] = {f: [] for f in fams}
    nuser: list[int] = []
    base_out = [r for r in out if r["family"] != TASKS_FAMILY]
    for r, n_u in zip(base_out, base_user_tokens(cfg, fmt, tok, thinking, base_out), strict=True):
        nuser.append(n_u)
        ntok[r["family"]].append(n_u + fit.tail[r["family"]])
    ntok[TASKS_FAMILY] = [s["prompt_tokens"] for s in side]
    if max(nuser) > fit.budget or max(ntok[TASKS_FAMILY]) > fit.budget:
        raise AssertionError("a v1 row's user turn or a tasks row's whole prompt exceeds context_len - answers_cap")
    b = fit.budget
    n_rows, n_train = len(out), len(out) - n_held
    rules = dict(cfg.provenance.rules)
    rules.update({
        "rows": f"{n_rows:,} rows = generic-selfstudy-v1's {len(base):,} + {n_add} tasks rows ({n_add / n_rows:.1%}); "
                f"held-out = the first {n_held} rows = v1's {N_HELDOUT} held-out rows + tasks rows 0-{n_heldout_add - 1}"
                f" ({n_heldout_add / n_held:.1%} tasks), train = the next {n_train:,} = v1's {len(base) - N_HELDOUT:,} "
                f"train rows + tasks rows {n_heldout_add}-{n_add - 1} ({(n_add - n_heldout_add) / n_train:.1%} tasks); "
                "in each block (b base + c tasks rows, each in its own order) position i holds the next tasks row iff "
                "floor((i + 1) c / (b + c)) > floor(i c / (b + c))",
        "base_rows": f"code / dialogue / web / puzzle / chat rows = generic-selfstudy-v1's {len(base):,} rows verbatim "
                     f"and in v1 order (pin generic-selfstudy-v1 contexts.jsonl sha256 {base_sha}; same ids, contexts, "
                     f"fill, templates); their own build rules (context_cap 7,500, max_prompt 8,192) are v1's; every v1 "
                     f"user turn <= {b:,} {spec.name} tokens (max {max(nuser):,})",
        "row_id": rules["row_id"] + "; tasks rows: tasks:<subtype>:<unit>#0 (unit: code:<repo> / FineWeb uid / "
                                    "MeetingBank uid / the first chat conversation's uid / carry: copy's row unit)",
        "tasks_schedule": "row k's (subtype, source): the shares " + json.dumps(TASKS_SHARES)
                          + " (rows per subtype and source over the family); held-out block = each subtype's "
                          "largest-remainder share of the held-out rows, each source within it likewise; within a "
                          "block a weighted round-robin (position i takes the pair with the largest deficit "
                          "c (i + 1) / n - taken); count / xref kinds cycle per (subtype, source) "
                          + json.dumps({f"{a}/{b_}": v for (a, b_), v in TASKS_KINDS.items()})
                          + "; quoted subtypes (next, kth, order, who-said xref) carry the optional clause 'If that "
                          "text does not occur above, say so.' on local indices j % 10 in {2, 5, 8} and quote an "
                          "absent one-word edit at j % 10 == 5",
        "tasks_length": f"row k's target whole prompt = round(2 ** (lo + (log2({b}) - lo) * u)) tokens, u = the first "
                        "draw of Random(int(sha256(salt \\0 'row' \\0 k))), lo = 10 (11 for xref-code / turn-chat / "
                        "chatrecall rows: >= 2 files / 3 turns fit); the whole prompt (receiver head + context + "
                        "'\\n\\n' + question + assistant-open tail; chat rows: the opener + the real prior turns + "
                        f"the question as a new user turn + the tail) is <= the target (<= {b:,})",
        "tasks_position": "position-bearing rows (next, span, kth, turn, locate, chatrecall, who-said xref): the "
                          "detail nearest u_pos of the context, u_pos = (rank + v) / N with v = the row rng's second "
                          "draw and rank = the row's place in sha256(salt \\0 'pos' \\0 k) order among the block's N "
                          "position-bearing rows (stratified uniform); other rows v",
        "tasks_documents": "code / web / dialogue: one document per row from pin generic-selfstudy-long-units-v1 "
                           f"(sha256 {hinfo['haystack_sha256'][:12]}...; side(s) {', '.join(TASKS_SIDES)} only, never "
                           "the pool side, decontaminated as v1): a repo's files in path order ('# file:' headers), a "
                           "FineWeb-long doc, a meeting's segments; minus every unit used by a row of "
                           + ", ".join(TASKS_EXCLUDE_PROMPT_PINS) + " and every part of the stage-1 pools "
                           + ", ".join(TASKS_EXCLUDE_POOL_PINS) + " (a repo with any excluded file excluded whole; "
                           f"kvt.data.pool.haystack_candidates keys code / web / dialogue; {hinfo['candidates']:,} "
                           "candidate units); candidates in sha256(salt \\0 'haystack' \\0 group) order; a row takes "
                           "the first unused doc whose natural length >= its context need + 64 and on whose head_tokens "
                           "cut the generator returns a task (generator rng Random(sha256(salt \\0 'gen' \\0 k)))",
        "tasks_chat": f"chat rows: whole AM-Qwen3 conversations of pin {CHAT_UNITS_PIN} (sha256 "
                      f"{cinfo['chat_units_sha256'][:12]}...; the legacy builder's AM-Qwen3 draw, seed 1, 6,000 rows, "
                      "one user / assistant exchange each, stored with Qwen3 markup), sides "
                      + ", ".join(TASKS_CHAT_SIDES) + " (never the pool side), minus v1's chat units; a row "
                      "stores the conversations as REAL TURNS (contexts row 'messages': user prompt and assistant "
                      "answer stripped, the answer's reasoning kept; empty 'context'; lily-merge decision 6b): the "
                      "receiver renders them in its own chat format as prior turns (each template's own past-"
                      "reasoning rule) and the question is a new final user turn (kvt.models.chat."
                      "conversation_ids). Golds are generated and verified on the PLAIN transcript (kvt.data."
                      "tasks_gen.plain_conversation: 'User: <message>' and 'Assistant: <reply>' joined by a blank "
                      "line, the reply's reasoning left out; quotable units never include a role label; sidecar "
                      "'plain'), whose messages must equal the stored turns; a conversation with an empty message, a "
                      "line starting 'User:' / 'Assistant:', an unclosed think block or any chat markup of any model "
                      f"is not used: {cinfo['dropped_not_plain']} dropped; minus every conversation whose message "
                      "texts (contents + reasoning) share a word 13-gram with the MRCR eval items (all 240 items' "
                      "user requests; every message of the items whose conversation fits the receiver's window: "
                      f"bins <= {ngram_info.get('mrcr_whole_bins', 'n/a')}) or with a LoCoMo conversation "
                      f"({ngram_info.get('locomo_conversations', 'n/a')}, pin eval-locomo-v1; builds since "
                      "2026-10-24), in sha256(salt \\0 'chat' \\0 uid) order; "
                      "packed while their rendered prior turns fit the target (at most 8; turn / chatrecall >= 3, "
                      "each <= a third of the budget; chatrecall >= 2 of one AM category), shuffled by Random(sha256("
                      "salt \\0 'pack' \\0 k)); 'my' = the user side, 'your' = the assistant side",
        "tasks_subtypes": "next = the line (code) / sentence after (70%) or before a quoted unique anchor (5-40 "
                          "tokens; prefer anchors with a word-Jaccard >= .5 look-alike); span = a paragraph from its "
                          "first 8 words (copy rule) / a whole def or class (60-800 tokens) of a named file; kth = the "
                          "unit holding the k-th (from start / end / first / last) occurrence of a term occurring 3-9 "
                          "times, each in its own unit (absent: occurrence n + 1); turn = a speaker's k-th turn / who "
                          "spoke before it / my k-th message / your reply to it; order = which of two quotes is "
                          "earlier / 4-6 shuffled quotes into document order; count = a term's count + its units, the "
                          "5 most used identifiers of a file, turns per speaker, years in order, functions of a file; "
                          "xref = file + def line of a function used in another file, callers of a function, the "
                          "target of an import alias, the speaker of a sentence + the sentence before; locate = file + "
                          "enclosing def / class, speaker + turn ordinal, paragraph number + first sentence; "
                          "chatrecall = the reply to my k-th (from start / end / most recent) request of an AM "
                          "category (math / code / science); carry = copy's first table / log rows verbatim "
                          f"(pin {TASKS_CARRY_PIN} contexts sha256 {carry_sha[:12]}..., copy order per block)",
        "tasks_checks": "every row re-derived from its final context (kvt.data.tasks_gen.verify; carry rows "
                        "kvt.data.copy_gen.verify); gates: each position decile 7-13% of the position-bearing rows, "
                        "kth / chatrecall look-alike after the gold >= 60%, absent share of quoted rows 8-12%, no "
                        "banned phrase in any question, no word 8-gram shared by a phrasing and an eval prompt "
                        "string (configs/evals, RULER questions, MRCR asks, LoCoMo questions), no MRCR / LoCoMo "
                        "13-gram in a used conversation; "
                        "every row's user text (v1 rows assembled, tasks rows context + question, chat rows every "
                        "message's content and reasoning + the question) encodes to ZERO "
                        "special / added tokens of the receiver tokenizer (all_special_ids + the added vocabulary: no "
                        "chat markup as text)",
        "tasks_gates": ("enforced (a failing gate refuses the build)" if gates else
                        "the statistical gates (position deciles, look-alike-after share, absent share) REPORTED, not "
                        "enforced (--report-gates): " + ("; ".join(gate_fail) if gate_fail else "none failed")),
        "tasks_salt": salt,
        "tasks_thinking": "off (through the receiver's thinking rule: toggle = off)",
        "tasks_phrasings": json.dumps(TG.PHRASINGS, sort_keys=True),
        "tasks_banned": "no question contains " + ", ".join(repr(x) for x in TG.BANNED),
        "tasks_counts": json.dumps(counts, sort_keys=True),
        "tasks_sidecar": "tasks_facts.json: per tasks row id, k, position, heldout, subtype, source, kind, target / "
                         "prompt / context / gold tokens, units used, question, gold (the generator's; the stage-2 "
                         "target is the receiver's own answer), detail, relative position, absent / quoted / "
                         "look-alike-after flags (carry rows: copy's facts) (not used in training)",
    })
    prov = {"context_cap": b, "max_prompt": b, "context_len": context_len, "answers_cap": answers_cap,
            "count_tokenizer": {"cut": f"{spec.tokenizer_id}@{spec.tokenizer_revision}", "fingerprint": fp,
                                "base_rows": "generic-selfstudy-v1's (cut Qwen/Qwen3-8B, pack Qwen/Qwen3-1.7B)"},
            "derived_from": {"builder": "kvt/data/selfstudy_build.py + kvt/data/tasks_gen.py (python -m "
                                        "kvt.data.selfstudy_build build --add-family tasks)",
                             "base_pin": TEMPLATE_SET, "base_sha256": base_sha, "long_units_pin": LONG_UNITS_PIN,
                             "long_units_sha256": hinfo["haystack_sha256"], "chat_units_pin": CHAT_UNITS_PIN,
                             "chat_units_sha256": cinfo["chat_units_sha256"], "carry_pin": TASKS_CARRY_PIN,
                             "carry_sha256": carry_sha, "carry_facts_sha256": carry_facts_sha, "model": spec.name},
            "rules": dict(sorted(rules.items()))}
    base_dir = paths.hot(paths.data_rel(pin))
    write_bytes_atomic(base_dir / "contexts.jsonl", payload)
    write_bytes_atomic(base_dir / "tasks_facts.json", side_bytes)
    st = {f: {"rows": len(ntok[f]), "heldout": sum(r["family"] == f for r in out[:n_held]),
              "prompt_tokens_p10_p50_p90_max": _q(ntok[f])} for f in fams}
    cmd = (f"python -m kvt.data.selfstudy_build build --model {model} --context-len {context_len} --answers-cap "
           f"{answers_cap} --length-rule budget --add-family tasks --add-rows {n_add} --add-heldout {n_heldout_add} "
           f"--add-salt {salt}{'' if gates else ' --report-gates'} --out-pin {pin}")
    write_json_atomic(base_dir / "MANIFEST.json", {
        "pin": pin, "files": [{"path": "contexts.jsonl", "size": len(payload), "sha256": sha256_bytes(payload)},
                              {"path": "tasks_facts.json", "size": len(side_bytes),
                               "sha256": sha256_bytes(side_bytes)}],
        "source": cmd, "provenance": prov, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stats": {"rows": n_rows, "heldout": n_held, "train": n_train, "thinking": thinking, "per_family": st,
                  "tasks": counts, "built_seconds": round(time.time() - t0)}})
    if config_out is not None:
        config_out.write_text(config_toml_tasks(pin, prov, model=spec.name, context_len=context_len,
                                                answers_cap=answers_cap, n_add=n_add, n_heldout_add=n_heldout_add,
                                                n_rows=n_rows, n_heldout=n_held, salt=salt))
    return {"pin": pin, "sha256": sha256_bytes(payload), "facts_sha256": sha256_bytes(side_bytes), "rows": n_rows,
            "heldout": n_held, "train": n_train, "per_family": st, "tasks": counts, "seconds": round(time.time() - t0)}


def pin_chat_units(draw: Path) -> Path:
    """Pin the legacy builder's AM-Qwen3 draw (seed 1, 6,000 rows of ``{file, start, category, id, prefix,
    response}``) as ``data/generic-selfstudy-chat-units-v1/units.jsonl``: one row per conversation on the self-study
    and stream sides (sha256('generic-v1\\0side\\0' + uid)[:8] % 10 >= 1; never the pool side 0), ``text`` = prefix +
    response verbatim (stage-1's chat unit text). Checked: the self-study side's prefixes equal the units pin's chat
    prefixes (the same draw)."""
    payload_in = bytes(read_bytes(draw))
    raw = [json.loads(x) for x in payload_in.split(b"\n") if x.strip()]
    _sha, units = read_units()
    known = {u["uid"]: u["prefix"] for u in units["chat"]}
    rows, sides = [], Counter()
    for r in raw:
        uid = f"am:{r['category']}:{r['start']}"
        side = int(hashlib.sha256(("generic-v1\0side\0" + uid).encode()).hexdigest()[:8], 16) % 10
        name = "pool" if side == 0 else "selfstudy" if side == 1 else "stream"
        sides[name] += 1
        if side == 1 and known.get(uid) != r["prefix"]:
            raise ValueError(f"{draw}: {uid} differs from (or is missing in) the {UNITS_PIN} chat prefix")
        if side == 0:
            continue
        try:
            parse_stored(CHAT_UNITS_PIN, r["prefix"] + r["response"])
        except ValueError as e:
            raise ValueError(f"{draw}: {uid} is not one complete user / assistant exchange") from e
        rows.append({"key": "chat", "family": "chat", "source": "am-qwen3", "uid": uid, "group": uid,
                     "side": name, "category": r["category"], "text": r["prefix"] + r["response"]})
    if sides["selfstudy"] != len(known):
        raise ValueError(f"{draw}: {sides['selfstudy']} self-study conversations, the units pin has {len(known)}")
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    prov = {"draw": str(draw.name), "draw_sha256": sha256_bytes(payload_in), "draw_rows": len(raw),
            "draw_rule": "the legacy kvt.generic_data AM-Qwen3 draw (a-m-team/AM-Qwen3-Distilled reasoning, seed 1, "
                         "6,000 rows; decontaminated as v1: 0 dropped), whose self-study side is the units pin's 580 "
                         "chat prefixes (checked byte for byte) and whose pool side is stage-1's chat units",
            "sides": "selfstudy (1) + stream (2-9) of sha256('generic-v1\\0side\\0' + uid)[:8] % 10; pool (0) dropped",
            "text": "prefix + response verbatim (Qwen3 markup, the response's <think> block kept; = stage-1's chat "
                    "unit text)", "per_side": dict(sides)}
    return _write_pin(CHAT_UNITS_PIN, payload, "units.jsonl", prov,
                      f"python -m kvt.data.selfstudy_build pin-chat-units {draw.name}")


# ------------------------------------------------------------------------------------------------- multichat family
MULTICHAT_FAMILY = "multichat"
FAMILIES_MC = (*FAMILIES, MULTICHAT_FAMILY)
MULTICHAT_BUILDER_VERSION = 2
"""1 = every history prefix tokenized whole on one core (the v3 / v4 pins); 2 = the fast build (same rows)."""


def multichat_command(model: str, base: str, pool_pin: str, context_len: int, answers_cap: int, pin: str) -> str:
    return (f"python -m kvt.data.selfstudy_build add-multichat --model {model} --base {base} --pool-pin {pool_pin} "
            f"--context-len {context_len} --answers-cap {answers_cap} --out-pin {pin}")


def config_toml_multichat(name: str, prov: Mapping[str, Any], *, base: str, cmd: str, n_rows: int, units_pin: str,
                          root: Path | None = None) -> str:
    """``configs/prompts/<name>.toml``: ``base``'s families / templates / assign / assemble verbatim + the multichat
    family (one template ``{ask}``: each row's final user turn is its fill), and the provenance."""
    src = ((root or paths.configs_dir()) / "prompts" / f"{base}.toml").read_text()
    i, j = src.index("# Row r of family f gets template"), src.index("# How the contexts were BUILT")
    what = (f"{name}: {base}'s 1,380 rows verbatim (same ids, contexts, instructions; their own length rule) plus a "
            f"6th family 'multichat' of {n_rows} rows: real multi-turn chats (pin {units_pin}: "
            "WildChat-4.8M, kvt/data/multichat.py), each row = the first k exchanges as the chat "
            "HISTORY (real prior turns in the receiver's chat format: the mapped prefix, markers included, as MRCR v2 "
            "presents a history) + a NEW native final user turn: half the rows the conversation's own next user "
            "message, half a refer-back question about an earlier user turn ([provenance.rules] multichat_*). Whole "
            "prompts <= context_len - answers_cap; histories spread evenly over five length bins up to that budget; "
            "conversations disjoint from the pair's stage-1 pool. Rows: row i = (code, dialogue, web, puzzle, chat, "
            "multichat)[i % 6], the first 120 rows (20 per family) held out. Built by " + cmd + ".")
    head = (textwrap.fill(what, width=118, initial_indent="# ", subsequent_indent="# ", break_on_hyphens=False)
            + f'\n\ncontexts = {{ pin = "{name}", file = "contexts.jsonl" }}\n\n')
    fam = ("\n# The multichat family: a chat row (contexts row with \"messages\" and an empty context; kvt/data/prompts.py)"
           "\n# whose instruction is its own final user turn (the fill 'ask'; kind / refer / turn / cut record how it was"
           "\n# drawn). Thinking off (agent default), like code / dialogue / web.\n[families.multichat]\nthinking = false"
           '\ntemplates = [\n  { name = "ask", text = "{ask}" },\n]\n')
    return head + src[i:j].rstrip() + "\n" + fam + "\n" + _prov_lines(prov)


def build_multichat(model: str, base: str, pool_pin: str, context_len: int, answers_cap: int, pin: str, *,
                    cache_dir: Path | None = None, config_out: Path | None = None,
                    log: Callable[[str], None] = print, jobs: int | None = None) -> dict[str, Any]:
    """``pin`` = prompt set ``base``'s rows verbatim (the receiver's own v1 / v2 set) + 276 multichat rows
    (:func:`kvt.data.multichat.stage2_rows`; conversations of the pair's stage-1 pool ``pool_pin`` excluded by uid),
    interleaved as row i = FAMILIES_MC[i % 6] (base row j -> 6 * (j // 5) + j % 5; held-out = the first 120 = 20 per
    family). Writes ``data/<pin>/{contexts.jsonl, multichat_rows.json, MANIFEST.json}`` (+ the TOML). Fast build
    (same rows): the history ladders are each exchange tokenized once (:meth:`BudgetFit.history_ladder`, checked),
    the scan stops when the bins are full, and the tokenization runs in ``jobs`` forked workers (default ``min(cores,
    32)``); a whole prompt is never tokenized twice."""
    from kvt.config.load import load_prompts
    from kvt.data import multichat as MC
    from kvt.data.sources import read_pin_shared
    from kvt.models.chat import for_spec, plain_problems
    from kvt.models.thinking import prompt_row_thinking

    t0 = time.time()
    cfg = load_prompts(base)
    spec, tok, fp = _tokenizer(model, cache_dir)
    check_base_tokenizer(cfg, spec, fp)
    fmt = for_spec(spec)
    thinking = {f: prompt_row_thinking(cfg.families[f].thinking, spec, None, None) for f in FAMILIES}
    thinking[MULTICHAT_FAMILY] = prompt_row_thinking(False, spec, None, None)
    fit = BudgetFit(tok, fmt, thinking, context_len, answers_cap)
    _man, base_sha, base_rows = read_pin(cfg.contexts.pin, cfg.contexts.file)
    per = len(base_rows) // len(FAMILIES)
    if len(base_rows) != per * len(FAMILIES) or [r["family"] for r in base_rows[:5]] != list(FAMILIES):
        raise ValueError(f"base set {base}: {len(base_rows)} rows are not {len(FAMILIES)} interleaved families")
    excl = pool_exclusion(pool_pin)
    units_pin = str(read_pin(pool_pin)[0]["provenance"]["multichat_build"]["units"]["pin"])   # the pool's own units
    _um, units_sha, units = read_pin_shared(units_pin)        # (read once: pool_exclusion read it too)
    cands = [u for u in units if u["uid"] not in excl["uids"]]
    log(f"[multichat] {len(units):,} units, {len(units) - len(cands)} in stage-1 pool {pool_pin} excluded")

    def prompt_tokens(msgs: Sequence[Mapping[str, str]], ask: str) -> int:
        try:
            return fit.chat_prompt_tokens(MULTICHAT_FAMILY, msgs, ask)
        except ValueError:          # the history / final turn boundary is not a token boundary: not built
            return fit.budget + 1

    rows, counts = MC.stage2_rows(cands, per, history_tokens=lambda m: fit.history_tokens(MULTICHAT_FAMILY, m),
                                  prompt_tokens=prompt_tokens, plain=lambda t: not plain_problems(tok, t),
                                  budget=fit.budget, family=MULTICHAT_FAMILY, log=log, jobs=jobs,
                                  ladder=lambda m, cap: fit.history_ladder(MULTICHAT_FAMILY, m, cap),
                                  prompt_estimate=lambda ask, h: fit.chat_prompt_estimate(MULTICHAT_FAMILY, ask, h))
    log(f"[multichat] stage-2 rows ({time.time() - t0:.0f}s)")
    side = [{"id": r["id"], **r.pop("_meta"), **r["fill"]} for r in rows]
    mc_tokens = [r.pop("_prompt_tokens") for r in rows]       # exact (checked by stage2_rows)
    by_fam = {f: [r for r in base_rows if r["family"] == f] for f in FAMILIES}
    by_fam[MULTICHAT_FAMILY] = rows
    out: list[dict[str, Any]] = []
    pos: Counter[str] = Counter()
    for i in range(per * len(FAMILIES_MC)):
        f = FAMILIES_MC[i % len(FAMILIES_MC)]
        out.append(by_fam[f][pos[f]])
        pos[f] += 1
    ntok: dict[str, list[int]] = {f: [] for f in FAMILIES_MC}

    base_out = [r for r in out if r["family"] != MULTICHAT_FAMILY]
    for r, n_u in zip(base_out, base_user_tokens(cfg, fmt, tok, thinking, base_out, jobs), strict=True):
        ntok[r["family"]].append(n_u + fit.tail[r["family"]])
    ntok[MULTICHAT_FAMILY] = mc_tokens
    if max(max(v) for v in ntok.values()) > fit.budget:
        raise AssertionError("a row's whole prompt exceeds context_len - answers_cap")
    payload = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out).encode("utf-8")
    side_bytes = (json.dumps(side, ensure_ascii=False, indent=0) + "\n").encode("utf-8")
    b = fit.budget
    hist_q = {str(k): _q([x["history_tokens"] for x in side if x["bin"] == k]) for k in range(len(MC.BINS))}
    mc_counts = {**counts, "kinds": dict(Counter(x["kind"] for x in side)),
                 "refer": dict(Counter(x["refer"] for x in side if x["refer"])),
                 "sources": dict(Counter(x["source"] for x in side)),
                 "conversations": len({x["uid"] for x in side}),
                 "rows_per_conversation": dict(Counter(Counter(x["uid"] for x in side).values())),
                 "history_tokens_p10_p50_p90_max_by_bin": hist_q}
    rules = dict(cfg.provenance.rules)
    bins = ", ".join(f"[{lo:,}, {min(hi, b):,})" for lo, hi in MC.BINS)
    rules.update({
        "rows": f"{per * 6:,} rows = {per} per family, interleaved (row i = family (code, dialogue, web, puzzle, chat, "
                "multichat)[i % 6]); the first 120 rows (20 per family) are the held-out rows, train = the next "
                f"{per * 6 - 120:,}",
        "base_rows": f"code / dialogue / web / puzzle / chat rows = {base}'s {len(base_rows):,} rows verbatim (pin "
                     f"{cfg.contexts.pin} {cfg.contexts.file} sha256 {base_sha}; same ids, contexts, fill, templates), "
                     f"base row j at position 6 * (j // 5) + j % 5; their own build rules are {base}'s "
                     f"(context_cap {cfg.provenance.context_cap:,}, max_prompt {cfg.provenance.max_prompt:,})",
        "row_id": rules["row_id"] + "; multichat rows: multichat:<conversation uid>#<k> (k = exchanges in the "
                                    "history)",
        "multichat_units": f"pin {units_pin} (sha256 {units_sha[:12]}...; WildChat-4.8M, "
                           "filters / decontamination / dedupe in its provenance, kvt/data/multichat.py) minus every "
                           f"conversation of the pair's stage-1 pool {pool_pin} (by uid: {len(units) - len(cands)} "
                           "excluded)",
        "multichat_rows": f"history = the conversation's first k exchanges verbatim (messages {{role, content}}; the "
                          "receiver's template renders them, markers included, as the mapped prefix); the row's "
                          f"history tokens (the receiver's render before a new user turn, without the opener) in one "
                          f"of the bins {bins}; rows spread evenly over the bins ({counts['needs_per_bin']}), file "
                          "order round robin over the bins; conversations in sha256('multichat-v1\\0conv\\0' + uid) "
                          f"order, each giving rows to its bins longest bin first, one per bin, at most "
                          f"{MC.MAX_ROWS_PER_CONV} per conversation; the cut within a bin and the refer-back draw from "
                          "Random(int(sha256('multichat-v1\\0cut\\0' + uid + '\\0' + bin))) (a shuffled list of the "
                          "bin's cuts, the first that fits); a conversation whose text encodes to special tokens of "
                          "the receiver's tokenizer, or a cut whose history / final turn boundary is not a token "
                          "boundary, is not used",
        "multichat_final_turn": "the native final user turn (the fill 'ask'): row r of the multichat rows in file "
                                "order is 'followup' for even r (the conversation's own next user message, stripped) "
                                "and 'refer' for odd r (a template of " + json.dumps(dict(MC.REFER_TEMPLATES))
                                + " with {nth} = the ordinal of user turn j, j uniform over the history's 1..k user "
                                "turns, the template uniform)",
        "multichat_length": f"the whole prompt (history + final user turn + assistant-open tail; "
                            f"kvt.models.chat.conversation_ids in receiver {spec.name}'s tokenizer and format, the "
                            f"row's mapped thinking flag) <= context_len - answers_cap = {b:,} tokens",
        "multichat_thinking": "off (agent default; mapped through the receiver's thinking rule)",
        "multichat_counts": json.dumps(mc_counts, sort_keys=True),
        "multichat_sidecar": "multichat_rows.json: per multichat row id, uid, source, source model, bin, history "
                             "tokens, exchanges, kind, refer template, turn, cut (not used in training)",
    })
    prov = {"context_cap": b, "max_prompt": b, "context_len": context_len, "answers_cap": answers_cap,
            "count_tokenizer": {"cut": f"{spec.tokenizer_id}@{spec.tokenizer_revision}", "fingerprint": fp,
                                "base_rows": f"{base}'s"},
            "derived_from": {"builder": "kvt/data/selfstudy_build.py + kvt/data/multichat.py (python -m "
                                        "kvt.data.selfstudy_build add-multichat)",
                             "base_set": base, "base_pin": cfg.contexts.pin, "base_sha256": base_sha,
                             "units_pin": units_pin, "units_sha256": units_sha, "pool_pin": pool_pin,
                             "pool_sha256": str(excl["pool_sha256"]), "model": spec.name},
            "rules": dict(sorted(rules.items()))}
    cmd = multichat_command(model, base, pool_pin, context_len, answers_cap, pin)
    base_dir = paths.hot(paths.data_rel(pin))
    write_bytes_atomic(base_dir / "contexts.jsonl", payload)
    write_bytes_atomic(base_dir / "multichat_rows.json", side_bytes)
    st = {f: {"rows": len(ntok[f]), "heldout": sum(r["family"] == f for r in out[:120]),
              "prompt_tokens_p10_p50_p90_max": _q(ntok[f])} for f in FAMILIES_MC}
    write_json_atomic(base_dir / "MANIFEST.json", {
        "pin": pin, "files": [{"path": "contexts.jsonl", "size": len(payload), "sha256": sha256_bytes(payload)},
                              {"path": "multichat_rows.json", "size": len(side_bytes),
                               "sha256": sha256_bytes(side_bytes)}],
        "source": cmd, "provenance": prov, "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "stats": {"rows": len(out), "heldout": 120, "thinking": thinking, "per_family": st, "multichat": mc_counts,
                  "builder_version": MULTICHAT_BUILDER_VERSION, "built_seconds": round(time.time() - t0)}})
    if config_out is not None:
        config_out.write_text(config_toml_multichat(pin, prov, base=base, cmd=cmd, n_rows=per,
                                                     units_pin=units_pin))
    return {"pin": pin, "sha256": sha256_bytes(payload), "rows": len(out), "per_family": st, "multichat": mc_counts,
            "seconds": round(time.time() - t0)}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kvt.data.selfstudy_build", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("pin-units", help="pin the exported self-study side units (--long: the widened long units)")
    u.add_argument("export_dir", type=Path)
    u.add_argument("--long", action="store_true")
    b = sub.add_parser("build", help="build one prompt-set pin at (L, A) with a receiver's tokenizer + chat format")
    b.add_argument("--model", required=True, help="receiver model (configs/models/<name>.toml)")
    b.add_argument("--context-len", type=int, required=True, help="stage-2 context length L")
    b.add_argument("--answers-cap", type=int, required=True, help="answer budget A (prompt <= L - A)")
    b.add_argument("--length-rule", choices=("v1", "budget"), required=True,
                   help="v1 = generic-selfstudy-v1's rule (contexts <= 7,500, user turn <= 8,192) counted in the "
                        "receiver's tokenizer + chat head (needs L - A = 8,192); budget = whole prompt <= L - A "
                        "(every --add-family build)")
    b.add_argument("--pool-pin", default=None,
                   help="the pair's stage-1 pool pin: its documents are excluded by identity (required without "
                        "--add-family; D19)")
    b.add_argument("--select", choices=("natural", "long"), default="natural",
                   help="natural = v1's packing; long = whole naturally long code / web / dialogue documents")
    b.add_argument("--min-context-tokens", type=int, default=None,
                   help="--select long: minimum natural document length (default: the row's context budget)")
    b.add_argument("--add-family", choices=ADD_FAMILIES, default=None,
                   help="generic-selfstudy-v1's rows verbatim + this generated family (6 families)")
    b.add_argument("--add-rows", "--retr-rows", dest="add_rows", type=int, default=None,
                   help=f"--add-family: rows (retrieval: 276 = the rows per family; copy: {COPY_ROWS}; tasks: {TASKS_ROWS})")
    b.add_argument("--add-salt", "--retr-salt", dest="add_salt", default=None,
                   help=f"--add-family: generator salt (retrieval {RETR_SALT}, copy {COPY_SALT}, tasks {TASKS_SALT})")
    b.add_argument("--add-heldout", type=int, default=None,
                   help=f"--add-family copy / tasks: added rows in the held-out block (default {COPY_HELDOUT} / {TASKS_HELDOUT})")
    b.add_argument("--report-gates", action="store_true",
                   help="--add-family tasks: report the statistical gates in the provenance instead of refusing the "
                        "build (each failure is recorded in [provenance.rules] tasks_gates)")
    b.add_argument("--out-pin", required=True)
    b.add_argument("--cache-dir", type=Path, default=None, help="HF hub cache holding the tokenizer files")
    b.add_argument("--config-out", type=Path, default=None, help="write the prompt-set TOML here")
    b.add_argument("--jobs", type=int, default=None, help="workers (default min(cores, 32); same rows at any)")
    m = sub.add_parser("add-multichat", help="a receiver's v1 / v2 set + the multichat family (6 families)")
    m.add_argument("--model", required=True, help="receiver model (configs/models/<name>.toml)")
    m.add_argument("--base", required=True, help="the receiver's own 5-family prompt set (configs/prompts/<base>.toml)")
    m.add_argument("--pool-pin", required=True, help="the pair's stage-1 pool pin (its conversations are excluded)")
    m.add_argument("--context-len", type=int, required=True)
    m.add_argument("--answers-cap", type=int, required=True)
    m.add_argument("--out-pin", required=True)
    m.add_argument("--cache-dir", type=Path, default=None)
    m.add_argument("--config-out", type=Path, default=None)
    m.add_argument("--jobs", type=int, default=None, help="tokenizer workers (default min(cores, 32); same rows at any)")
    pc = sub.add_parser("pin-chat-units", help="pin the AM-Qwen3 draw's self-study + stream conversations")
    pc.add_argument("draw", type=Path, help="the legacy builder's am-qwen3-reasoning-s1-n6000.jsonl")
    c = sub.add_parser("check-v1", help="v1's length rule must reproduce the generic-selfstudy-v1 pin")
    c.add_argument("--cache-dir", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "pin-units":
        print(pin_long_units(a.export_dir) if a.long else pin_units(a.export_dir))
        return 0
    if a.cmd == "pin-chat-units":
        print(pin_chat_units(a.draw))
        return 0
    if a.cmd == "add-multichat":
        out = build_multichat(a.model, a.base, a.pool_pin, a.context_len, a.answers_cap, a.out_pin,
                              cache_dir=a.cache_dir, config_out=a.config_out, jobs=a.jobs)
        print(json.dumps(out, indent=1))
        return 0
    if a.cmd == "check-v1":
        out = check_v1(a.cache_dir)
        print(json.dumps(out, indent=1))
        return 0 if out["equal"] else 1
    if a.add_family:
        if a.select != "natural" or a.min_context_tokens is not None:
            raise SystemExit("--add-family builds on generic-selfstudy-v1's rows: no --select long / --min-context-tokens")
        if a.length_rule != "budget" or a.pool_pin is not None:
            raise SystemExit("--add-family: --length-rule budget, no --pool-pin (each family names its exclusions)")
        out = build_added(a.model, a.context_len, a.answers_cap, a.out_pin, add_family=a.add_family,
                          n_add=a.add_rows, salt=a.add_salt, n_heldout_add=a.add_heldout, cache_dir=a.cache_dir,
                          config_out=a.config_out, report_gates=a.report_gates)
        print(json.dumps(out, indent=1))
        return 0
    if a.pool_pin is None:
        raise SystemExit("build: --pool-pin (the pair's stage-1 pool pin) is required: its documents are excluded")
    out = build(a.model, a.context_len, a.answers_cap, a.out_pin, length_rule=a.length_rule, pool_pin=a.pool_pin,
                select=a.select, min_context_tokens=a.min_context_tokens, cache_dir=a.cache_dir,
                config_out=a.config_out, jobs=a.jobs)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
