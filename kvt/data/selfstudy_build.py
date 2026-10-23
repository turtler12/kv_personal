"""Stage-2 self-study prompt sets of the generic-v1 split, PARAMETRIC in the stage-2 length, one build per (receiver
tokenizer + chat format, context length L, answer budget A)::

    python -m kvt.data.selfstudy_build build --model qwen3-8b --context-len 32768 --answers-cap 1024 \\
        --out-pin generic-selfstudy-L32k-qwen3-v1 --cache-dir $HF_HUB_CACHE [--config-out configs/prompts/<pin>.toml]
    python -m kvt.data.selfstudy_build check-v1 --cache-dir $HF_HUB_CACHE      # the v1 length rule -> v1, byte for byte
    python -m kvt.data.selfstudy_build pin-units <export_dir>                   # once: the units pin (see below)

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

Output: ``data/<pin>/{contexts.jsonl, MANIFEST.json}`` on hot disk in the v1 pin format (rows ``{id, family, context,
fill}``; manifest: pin, files with size + sha256, provenance (== the TOML's ``[provenance]``), source, created, stats)
and the prompt-set TOML (``--config-out``): v1's families / templates / assign / assemble with this build's provenance.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from collections import Counter
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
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

    def pin_row(self) -> dict[str, Any]:
        return {"id": self.id, "family": self.family, "context": self.context, "fill": self.fill}


def family_rows(fam: str, units: Any, need: int, fit: Fit, cfg: PromptSetConfig) -> list[Built]:
    """``need`` rows of one family from its self-study units, in unit order (old ``selfstudy_rows_for``)."""
    out: list[Built] = []

    def add(uid: str, source: str, context: str, idx: int, fill: Mapping[str, str]) -> bool:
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
            return False
        stored = context if fam == "chat" else context.rstrip()
        out.append(Built(rid, fam, source, t.name, stored, fill, fit.prompt_tokens(fam, context, ins), n_ctx))
        return True

    def instruction(rid: str, fill: Mapping[str, str] | None = None) -> str:
        if fill is None:   # packing estimate: the hashed template, fill values empty
            t = _hashed(cfg, fam, rid)
            return t.text.format(**{f: "" for f in _fields(t.text)})
        t = _template(cfg, fam, rid, fill)
        return t.text.format(**{f: fill[f] for f in _fields(t.text)})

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


def build_rows(units: Mapping[str, list[dict[str, Any]]], fit: Fit, cfg: PromptSetConfig, *, n: int = N_ROWS,
               log: Callable[[str], None] = print) -> tuple[list[Built], dict[str, list[Built]]]:
    """(rows in file order, rows per family): ``n // 5`` per family, interleaved (row i = FAMILIES[i % 5])."""
    per = n // len(FAMILIES)
    fam_rows = {}
    for fam in FAMILIES:
        t0 = time.time()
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
               model: str, chat: str, units_sha: str) -> dict[str, Any]:
    """The provenance block of a budget build: v1's rules with the length rules replaced (module doc)."""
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
    return {"context_cap": b, "max_prompt": b, "context_len": context_len, "answers_cap": answers_cap,
            "count_tokenizer": {"cut": tokenizer, "pack": tokenizer, "fingerprint": fingerprint},
            "derived_from": {"builder": "kvt/data/selfstudy_build.py (python -m kvt.data.selfstudy_build build)",
                             "units_pin": UNITS_PIN, "units_sha256": units_sha,
                             "templates": f"configs/prompts/{TEMPLATE_SET}.toml", "model": model},
            "rules": dict(sorted(rules.items()))}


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
                root: Path | None = None) -> str:
    """``configs/prompts/<name>.toml``: the families / templates / assign / assemble block of TEMPLATE_SET's TOML
    verbatim, this build's contexts pin and provenance."""
    src = ((root or paths.configs_dir()) / "prompts" / f"{TEMPLATE_SET}.toml").read_text()
    i, j = src.index("# Row r of family f gets template"), src.index("# How the contexts were BUILT")
    body = src[i:j].rstrip() + "\n"
    head = (f"# {name}: generic-selfstudy-v1 with ONE change, the length rule: every row's whole prompt (receiver "
            f"{model}'s chat head + context +\n# instruction + assistant-open tail) is <= context_len - answers_cap = "
            f"{context_len} - {answers_cap} tokens of {model}'s own tokenizer (v1: contexts\n# cut to 7,500 Qwen3-8B "
            "tokens). Same units (pinned sources, side split, decontamination, order), templates + assignment,\n"
            "# families, 1,380 rows (276 per family, interleaved, first 100 held out), row-id scheme. Built by\n"
            f"# python -m kvt.data.selfstudy_build build --model {model} --context-len {context_len} --answers-cap "
            f"{answers_cap} --out-pin {name}\n# (kvt/data/selfstudy_build.py; its check-v1 reproduces the v1 pin byte "
            "for byte with v1's length rule).\n\n"
            f'contexts = {{ pin = "{name}", file = "contexts.jsonl" }}\n\n')
    p = dict(prov)
    lines = ["# How the contexts were BUILT (recorded provenance; the pin manifest's provenance block must match).",
             "[provenance]"]
    for k in ("context_cap", "max_prompt", "context_len", "answers_cap", "count_tokenizer", "derived_from"):
        lines.append(f"{k} = {_toml_value(p[k])}")
    lines += ["", "[provenance.rules]"]
    lines += [f"{k} = {_toml_value(v)}" for k, v in p["rules"].items()]
    return head + body + "\n" + "\n".join(lines) + "\n"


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


def _tokenizer(model: str, cache_dir: Path | None) -> tuple[Any, Any, str]:
    from kvt.config.load import load_model
    from kvt.models.registry import load_tokenizer, tokenizer_fingerprint

    spec = load_model(model)
    tok = load_tokenizer(spec, cache_dir=cache_dir)
    return spec, tok, tokenizer_fingerprint(tok)


def build(model: str, context_len: int, answers_cap: int, pin: str, *, cache_dir: Path | None = None,
          config_out: Path | None = None, log: Callable[[str], None] = print) -> dict[str, Any]:
    """Build prompt-set pin ``pin`` for receiver ``model`` at (L, A) and write it (+ the TOML at ``config_out``)."""
    from kvt.config.load import load_prompts
    from kvt.models.chat import for_spec
    from kvt.models.thinking import prompt_row_thinking

    t0 = time.time()
    cfg = load_prompts(TEMPLATE_SET)
    spec, tok, fp = _tokenizer(model, cache_dir)
    fmt = for_spec(spec)
    thinking = {f: prompt_row_thinking(cfg.families[f].thinking, spec, None, None) for f in FAMILIES}
    units_sha, units = read_units()
    fit = BudgetFit(tok, fmt, thinking, context_len, answers_cap)
    rows, fam_rows = build_rows(units, fit, cfg, log=log)
    payload = encode_rows(rows)
    prov = provenance(cfg, context_len=context_len, answers_cap=answers_cap,
                      tokenizer=f"{spec.tokenizer_id}@{spec.tokenizer_revision}", fingerprint=fp, model=spec.name,
                      chat=spec.chat, units_sha=units_sha)
    st = stats(rows, fam_rows)
    if max(r.prompt_tokens for r in rows) > context_len - answers_cap:
        raise AssertionError("a row's whole prompt exceeds context_len - answers_cap")
    _write_pin(pin, payload, "contexts.jsonl", prov,
               f"python -m kvt.data.selfstudy_build build --model {model} --context-len {context_len} --answers-cap "
               f"{answers_cap} --out-pin {pin}",
               {"stats": {"rows": len(rows), "heldout": N_HELDOUT, "thinking": thinking, "per_family": st,
                          "built_seconds": round(time.time() - t0)}})
    if config_out is not None:
        config_out.write_text(config_toml(pin, prov, model=spec.name, context_len=context_len,
                                          answers_cap=answers_cap))
    return {"pin": pin, "sha256": sha256_bytes(payload), "rows": len(rows), "per_family": st,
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


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m kvt.data.selfstudy_build", description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    u = sub.add_parser("pin-units", help="pin the exported self-study side units")
    u.add_argument("export_dir", type=Path)
    b = sub.add_parser("build", help="build one prompt-set pin at (L, A) with a receiver's tokenizer + chat format")
    b.add_argument("--model", required=True, help="receiver model (configs/models/<name>.toml)")
    b.add_argument("--context-len", type=int, required=True, help="stage-2 context length L")
    b.add_argument("--answers-cap", type=int, required=True, help="answer budget A (prompt <= L - A)")
    b.add_argument("--out-pin", required=True)
    b.add_argument("--cache-dir", type=Path, default=None, help="HF hub cache holding the tokenizer files")
    b.add_argument("--config-out", type=Path, default=None, help="write the prompt-set TOML here")
    c = sub.add_parser("check-v1", help="v1's length rule must reproduce the generic-selfstudy-v1 pin")
    c.add_argument("--cache-dir", type=Path, default=None)
    a = ap.parse_args(argv)
    if a.cmd == "pin-units":
        print(pin_units(a.export_dir))
        return 0
    if a.cmd == "check-v1":
        out = check_v1(a.cache_dir)
        print(json.dumps(out, indent=1))
        return 0 if out["equal"] else 1
    out = build(a.model, a.context_len, a.answers_cap, a.out_pin, cache_dir=a.cache_dir, config_out=a.config_out)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
