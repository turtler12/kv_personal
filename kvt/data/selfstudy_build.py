"""Stage-2 self-study prompt sets of the generic-v1 split, PARAMETRIC in the stage-2 length, one build per (receiver
tokenizer + chat format, context length L, answer budget A)::

    python -m kvt.data.selfstudy_build build --model qwen3-8b --context-len 32768 --answers-cap 1024 \\
        --out-pin generic-selfstudy-L32k-qwen3-v1 --cache-dir $HF_HUB_CACHE [--config-out configs/prompts/<pin>.toml]
    python -m kvt.data.selfstudy_build check-v1 --cache-dir $HF_HUB_CACHE      # the v1 length rule -> v1, byte for byte
    python -m kvt.data.selfstudy_build pin-units <export_dir>                   # once: the units pin (see below)
    python -m kvt.data.selfstudy_build build ... --select long [--min-context-tokens M]   # whole long documents
    python -m kvt.data.selfstudy_build pin-units --long <export_dir>            # once: the long units pin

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
    """generic-selfstudy-v1's length rule (old CONTEXT_TOKENS = 7,500 / MAX_PROMPT = 8,192; Qwen3 head, no tail)."""

    name = "v1"

    def __init__(self, tok: Any) -> None:
        self.tok = tok

    def count(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False))

    def prompt_tokens(self, family: str, context: str, instruction: str) -> int:
        return self.count(LEGACY_HEAD + user_text(family, context, instruction))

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


Fit = LegacyV1Fit | BudgetFit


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
            if not u["prefix"].startswith(LEGACY_HEAD):
                raise ValueError(f"chat unit {u['uid']}: prefix does not open with the legacy user head")
            add(u["uid"], "am-qwen3", u["prefix"][len(LEGACY_HEAD):], 0, {})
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
               min_context_tokens: int | None = None, counts: dict[str, Any] | None = None
               ) -> tuple[list[Built], dict[str, list[Built]]]:
    """(rows in file order, rows per family): ``n // 5`` per family, interleaved (row i = FAMILIES[i % 5]).
    ``long_units`` given: code / web / dialogue by :func:`long_family_rows` (``--select long``; their counts go to
    ``counts``), puzzle / chat from ``units`` as v1."""
    per = n // len(FAMILIES)
    fam_rows = {}
    for fam in FAMILIES:
        t0 = time.time()
        if long_units is not None and fam in LONG_FAMILIES:
            fam_rows[fam], c = long_family_rows(fam, long_units[fam], per, fit, cfg, min_context_tokens)
            if counts is not None:
                counts[fam] = c
        else:
            src = {s: units[s] for s in PUZZLE_SOURCES} if fam == "puzzle" else units[fam]
            fam_rows[fam] = family_rows(fam, src, per, fit, cfg)
        log(f"[selfstudy] {fam}: {len(fam_rows[fam])} rows ({time.time() - t0:.0f}s)")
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
               model: str, chat: str, units_sha: str, long: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The provenance block of a budget build: v1's rules with the length rules replaced (module doc); ``long`` =
    ``{units_sha, units_prov, min_context_tokens, counts}`` of a ``--select long`` build (its document rules,
    sources, minimum and counts)."""
    b = context_len - answers_cap
    rules = dict(base.provenance.rules)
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
               "templates": f"configs/prompts/{TEMPLATE_SET}.toml", "model": model}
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
                select: str = "natural", min_context_tokens: int | None = None, root: Path | None = None) -> str:
    """``configs/prompts/<name>.toml``: the families / templates / assign / assemble block of TEMPLATE_SET's TOML
    verbatim, this build's contexts pin and provenance."""
    src = ((root or paths.configs_dir()) / "prompts" / f"{TEMPLATE_SET}.toml").read_text()
    i, j = src.index("# Row r of family f gets template"), src.index("# How the contexts were BUILT")
    body = src[i:j].rstrip() + "\n"
    cmd = (f"python -m kvt.data.selfstudy_build build --model {model} --context-len {context_len} --answers-cap "
           f"{answers_cap} --select {select}"
           + ("" if min_context_tokens is None else f" --min-context-tokens {min_context_tokens}")
           + f" --out-pin {name}")
    budget = (f"every row's whole prompt (receiver {model}'s chat head + context + instruction + assistant-open "
              f"tail) is <= context_len - answers_cap = {context_len} - {answers_cap} tokens of {model}'s own "
              "tokenizer (v1: contexts cut to 7,500 Qwen3-8B tokens)")
    if select == "long":
        mtxt = "the row's context budget" if min_context_tokens is None else f"{min_context_tokens:,} tokens"
        what = (f"{name}: generic-selfstudy-v1's families, templates + assignment, 1,380 rows (276 per family, "
                f"interleaved, first 100 held out) and row-id scheme, with LONG contexts: {budget}. Code / web / "
                f"dialogue rows are whole naturally long documents (one repo / FineWeb doc / meeting of natural "
                f"length >= {mtxt}, widened candidate sources: see [provenance.rules]); puzzle / chat rows are v1's.")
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


def long_stats(fam_rows: Mapping[str, Sequence[Built]]) -> dict[str, Any]:
    """Rows of each family at or above 16k / 30k whole-prompt tokens."""
    return {f: {"rows_ge_16k": sum(r.prompt_tokens >= 16_384 for r in rs),
                "rows_ge_30k": sum(r.prompt_tokens >= 30_000 for r in rs)} for f, rs in fam_rows.items()}


def build(model: str, context_len: int, answers_cap: int, pin: str, *, select: str = "natural",
          min_context_tokens: int | None = None, cache_dir: Path | None = None, config_out: Path | None = None,
          log: Callable[[str], None] = print) -> dict[str, Any]:
    """Build prompt-set pin ``pin`` for receiver ``model`` at (L, A) and write it (+ the TOML at ``config_out``).
    ``select``: ``natural`` (v1's packing over the v1 units) or ``long`` (whole naturally long code / web / dialogue
    documents of the long units pin with natural length >= ``min_context_tokens``, default the row's context
    budget; puzzle / chat as v1)."""
    from kvt.config.load import load_prompts
    from kvt.models.chat import for_spec
    from kvt.models.thinking import prompt_row_thinking

    if select not in ("natural", "long"):
        raise ValueError(f"select must be natural | long, got {select!r}")
    if min_context_tokens is not None and select != "long":
        raise ValueError("--min-context-tokens applies to --select long only")
    t0 = time.time()
    cfg = load_prompts(TEMPLATE_SET)
    spec, tok, fp = _tokenizer(model, cache_dir)
    fmt = for_spec(spec)
    thinking = {f: prompt_row_thinking(cfg.families[f].thinking, spec, None, None) for f in FAMILIES}
    units_sha, units = read_units()
    fit = BudgetFit(tok, fmt, thinking, context_len, answers_cap)
    long = None
    counts: dict[str, Any] = {}
    if select == "long":
        long_man, long_sha, long_rows = read_pin(LONG_UNITS_PIN)
        long_units: dict[str, list[dict[str, Any]]] = {}
        for r in long_rows:
            long_units.setdefault(r["key"], []).append(r)
        rows, fam_rows = build_rows(units, fit, cfg, log=log, long_units=long_units,
                                    min_context_tokens=min_context_tokens, counts=counts)
        for f, c in long_stats(fam_rows).items():
            counts.setdefault(f, {}).update(c)
        long = {"units_sha": long_sha, "units_prov": long_man["provenance"],
                "min_context_tokens": min_context_tokens, "counts": counts}
    else:
        rows, fam_rows = build_rows(units, fit, cfg, log=log)
    payload = encode_rows(rows)
    prov = provenance(cfg, context_len=context_len, answers_cap=answers_cap,
                      tokenizer=f"{spec.tokenizer_id}@{spec.tokenizer_revision}", fingerprint=fp, model=spec.name,
                      chat=spec.chat, units_sha=units_sha, long=long)
    st = stats(rows, fam_rows)
    if max(r.prompt_tokens for r in rows) > context_len - answers_cap:
        raise AssertionError("a row's whole prompt exceeds context_len - answers_cap")
    cmd = (f"python -m kvt.data.selfstudy_build build --model {model} --context-len {context_len} --answers-cap "
           f"{answers_cap} --select {select}"
           + ("" if min_context_tokens is None else f" --min-context-tokens {min_context_tokens}") + f" --out-pin {pin}")
    _write_pin(pin, payload, "contexts.jsonl", prov, cmd,
               {"stats": {"rows": len(rows), "heldout": N_HELDOUT, "thinking": thinking, "per_family": st,
                          "long": counts, "built_seconds": round(time.time() - t0)}})
    if config_out is not None:
        config_out.write_text(config_toml(pin, prov, model=spec.name, context_len=context_len,
                                          answers_cap=answers_cap, select=select,
                                          min_context_tokens=min_context_tokens))
    return {"pin": pin, "sha256": sha256_bytes(payload), "rows": len(rows), "per_family": st, "long": counts,
            "seconds": round(time.time() - t0)}


def check_v1(cache_dir: Path | None = None, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Build with v1's length rule (Qwen3-8B tokenizer) and compare with the generic-selfstudy-v1 pin byte for byte."""
    from kvt.config.load import load_prompts

    cfg = load_prompts(TEMPLATE_SET)
    _spec, tok, _fp = _tokenizer("qwen3-8b", cache_dir)
    _units_sha, units = read_units()
    rows, _ = build_rows(units, LegacyV1Fit(tok), cfg, log=log)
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
    rows, side = [], []
    for pl in plans:
        u, f = doc_of[pl["k"]], pl["facts"]

        def ins(c: str, f: Any = f, pl: dict = pl) -> str:
            return RG.insert_records(c.rstrip(), f.records, pl["fracs"])[0]

        def fits(c: str, f: Any = f, pl: dict = pl) -> bool:
            return fit.prompt_tokens(RETR_FAMILY, ins(c), f.question) <= pl["target"]

        cut = head_cut(fit.tok, u["text"], pl["need"], fits)
        context, offs = RG.insert_records(cut.rstrip(), f.records, pl["fracs"])
        context = context.rstrip()
        if any(context.count(r) != 1 for r in f.records):
            raise AssertionError(f"retrieval row {pl['k']}: a record is missing or repeated in its context")
        rid = f"{RETR_FAMILY}:{u['uid']}#0"
        n_prompt = fit.prompt_tokens(RETR_FAMILY, context, f.question)
        rows.append(Built(rid, RETR_FAMILY, "fineweb+synthetic", "question", context, {"question": f.question},
                          n_prompt, fit.count(context),
                          {"subtype": f.subtype, "target": pl["target"], "side": u["side"]}))
        side.append({"id": rid, "k": pl["k"], "subtype": f.subtype, "target_tokens": pl["target"],
                     "target_raised": pl["raised"], "prompt_tokens": n_prompt,
                     "haystack": {"uid": u["uid"], "side": u["side"]},
                     "records": [{"text": r, "offset": o} for r, o in zip(f.records, offs, strict=True)],
                     "question": f.question, "answer": f.answer, "detail": f.detail})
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
           f"{answers_cap} --add-family retrieval --retr-rows {n_add} --retr-salt {salt} --out-pin {name}")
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


def build_added(model: str, context_len: int, answers_cap: int, pin: str, *, add_family: str, n_add: int,
                salt: str = RETR_SALT, exclude_pins: Sequence[str] = RETR_EXCLUDE_PINS,
                cache_dir: Path | None = None, config_out: Path | None = None,
                log: Callable[[str], None] = print) -> dict[str, Any]:
    """``pin`` = generic-selfstudy-v1's rows verbatim + ``n_add`` rows of ``add_family`` (only ``retrieval``),
    interleaved as row i = FAMILIES6[i % 6] (v1 row j -> 6 * (j // 5) + j % 5; held-out = the first 120 = 20 per
    family). Writes ``data/<pin>/{contexts.jsonl, retrieval_facts.json, MANIFEST.json}`` (+ the TOML)."""
    from kvt.config.load import load_prompts
    from kvt.data import retrieval_gen as RG
    from kvt.data.prompts import assemble
    from kvt.models.chat import for_spec, user_ids
    from kvt.models.thinking import prompt_row_thinking

    if add_family != RETR_FAMILY:
        raise ValueError(f"--add-family: only {RETR_FAMILY!r} is implemented")
    t0 = time.time()
    cfg = load_prompts(TEMPLATE_SET)
    spec, tok, fp = _tokenizer(model, cache_dir)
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
    for r in out:
        if r["family"] == RETR_FAMILY:
            continue
        a = assemble(cfg, r)
        ntok[r["family"]].append(len(user_ids(fmt, tok, a.context + a.instruction, thinking=thinking[r["family"]]))
                                 + fit.tail[r["family"]])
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
    b.add_argument("--select", choices=("natural", "long"), default="natural",
                   help="natural = v1's packing; long = whole naturally long code / web / dialogue documents")
    b.add_argument("--min-context-tokens", type=int, default=None,
                   help="--select long: minimum natural document length (default: the row's context budget)")
    b.add_argument("--add-family", choices=(RETR_FAMILY,), default=None,
                   help="generic-selfstudy-v1's rows verbatim + this generated family (6 families)")
    b.add_argument("--retr-rows", type=int, default=276, help="--add-family retrieval: rows (= rows per family)")
    b.add_argument("--retr-salt", default=RETR_SALT, help="--add-family retrieval: generator salt")
    b.add_argument("--out-pin", required=True)
    b.add_argument("--cache-dir", type=Path, default=None, help="HF hub cache holding the tokenizer files")
    b.add_argument("--config-out", type=Path, default=None, help="write the prompt-set TOML here")
    c = sub.add_parser("check-v1", help="v1's length rule must reproduce the generic-selfstudy-v1 pin")
    c.add_argument("--cache-dir", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "pin-units":
        print(pin_long_units(a.export_dir) if a.long else pin_units(a.export_dir))
        return 0
    if a.cmd == "check-v1":
        out = check_v1(a.cache_dir)
        print(json.dumps(out, indent=1))
        return 0 if out["equal"] else 1
    if a.add_family:
        if a.select != "natural" or a.min_context_tokens is not None:
            raise SystemExit("--add-family builds on generic-selfstudy-v1's rows: no --select long / --min-context-tokens")
        out = build_added(a.model, a.context_len, a.answers_cap, a.out_pin, add_family=a.add_family,
                          n_add=a.retr_rows, salt=a.retr_salt, cache_dir=a.cache_dir, config_out=a.config_out)
        print(json.dumps(out, indent=1))
        return 0
    out = build(a.model, a.context_len, a.answers_cap, a.out_pin, select=a.select,
                min_context_tokens=a.min_context_tokens, cache_dir=a.cache_dir, config_out=a.config_out)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
