"""Prompt sets (DECISIONS #16): ``configs/prompts/<name>.toml`` + its pinned contexts -> assembled prompt rows.

The TOML (:class:`kvt.config.schema.PromptSetConfig`) holds every instruction the receiver is asked, the per-family
thinking flags, the template-assignment rule and the assembly; the pin ``data/<contexts.pin>/<contexts.file>`` holds
only the contexts, rows ``{"id", "family", "context", "fill"}`` in prompt order (SCHEMAS.md section 13), and its
manifest's ``provenance`` block must equal the TOML's ``[provenance]`` table.

Row r of family f: template ``t = templates[int(sha256(salt \\0 tag \\0 id), 16) % len(templates)]``, or
``templates[0]`` when a ``{field}`` of ``t`` is missing or empty in the row's ``fill``; instruction =
``t.text.format(**fill)``; user text = ``assemble.template`` over (context, instruction), ``assemble.empty_instruction``
when the instruction is "". :class:`PromptRow` splits that text at the instruction: ``context`` = the text before it
(what the source prefills under ``SelfStudyData.mapped = "context"``), ``instruction`` = the rest; the chat format
wraps ``context + instruction`` (``kvt.models.chat.user_ids``). Prompts are text, tokenized per receiver.

Identity is content only: ``PromptSet.sha = h16([[id, user text, thinking], ...])`` in row order (the ``prompt_sha``
of ``answers_key`` / ``run_key``); a row with a chat history appends ``[[role, content, reasoning], ...]`` to its entry
(rows without one hash as before, so every existing set keeps its sha). Split rule of a ``SelfStudyData`` recipe:
held-out = the first ``n_heldout`` rows, train = the next ``n_train``.

**Chat rows** (lily-merge 2026-10-23, decision 6b): a contexts row may carry ``"messages"`` (``[{"role", "content"[,
"reasoning"]}, ...]``: a conversation opening with a user message and ending with an assistant reply) with an empty
``"context"``. Its :class:`PromptRow` has ``history`` = those messages (real prior turns in the receiver's chat format,
the mapped prefix), ``context`` "" and ``instruction`` = the row's instruction (the assembly template's text after the
context): the self-study question as a new final user turn.
"""

from __future__ import annotations

import hashlib
import re
import string
from collections.abc import Mapping, Sequence
from pathlib import Path

from kvt.config.keys import h16
from kvt.config.load import load_prompts, to_dict
from kvt.config.schema import InstructionTemplate, PromptSetConfig
from kvt.data.base import PromptRow, PromptSet
from kvt.data.sources import read_pin

__all__ = ["assemble", "contexts_from_legacy", "load_prompt_set", "prompt_sha", "split_rows"]


def prompt_sha(rows: Sequence[PromptRow]) -> str:
    """The content hash of a prompt set (module docstring)."""
    return h16([[r.id, r.context + r.instruction, r.thinking]
                + ([[[m.role, m.content, m.reasoning] for m in r.history]] if r.history else []) for r in rows])


def _fields(text: str) -> set[str]:
    return {f for _, f, _, _ in string.Formatter().parse(text) if f}


def _template(cfg: PromptSetConfig, family: str, row_id: str, fill: Mapping[str, str]) -> InstructionTemplate:
    a, ts = cfg.assign, cfg.families[family].templates
    t = ts[int(hashlib.sha256("\0".join((a.salt, a.tag, row_id)).encode()).hexdigest(), 16) % len(ts)]
    return t if all(fill.get(f) for f in _fields(t.text)) else ts[0]


def assemble(cfg: PromptSetConfig, row: Mapping[str, object]) -> PromptRow:
    """The prompt row of one contexts row (module docstring)."""
    rid, family, context, fill = row["id"], row["family"], row["context"], row["fill"]
    raw = row.get("messages")
    if not (isinstance(rid, str) and isinstance(context, str) and (context or raw) and isinstance(fill, Mapping)
            and all(isinstance(v, str) for v in fill.values())):
        raise ValueError(f"prompt set {cfg.name}: bad contexts row {rid!r} (id, family, context, fill)")
    if family not in cfg.families:
        raise ValueError(f"prompt set {cfg.name}: row {rid} has unknown family {family!r}")
    instruction = _template(cfg, family, rid, fill).text.format(**fill)
    if raw is not None:
        return _chat_row(cfg, rid, str(family), context, instruction, raw)
    if instruction:
        head, tail = cfg.assemble.template.split("{instruction}")
        first, rest = head.format(context=context), instruction + tail.format(context=context)
    else:
        first, rest = cfg.assemble.empty_instruction.format(context=context), ""
    return PromptRow(id=rid, context=first, instruction=rest, thinking=cfg.families[family].thinking, family=family)


def _chat_row(cfg: PromptSetConfig, rid: str, family: str, context: str, instruction: str, raw: object) -> PromptRow:
    """A chat row (module docstring): history = the messages, the instruction a new final user turn."""
    from kvt.models.chat import Message

    if context or not isinstance(raw, list) or not raw or not instruction:
        raise ValueError(f"prompt set {cfg.name}: chat row {rid} needs an empty context, messages and an instruction")
    history = tuple(Message.of(m) for m in raw)
    if history[0].role != "user" or history[-1].role != "assistant":
        raise ValueError(f"prompt set {cfg.name}: chat row {rid}'s messages must open with the user and end with an "
                         "assistant reply")
    _head, tail = cfg.assemble.template.split("{instruction}")
    return PromptRow(id=rid, context="", instruction=instruction + tail.format(context=""),
                     thinking=cfg.families[family].thinking, family=family, history=history)


def load_prompt_set(name: str, *, root: Path | None = None) -> PromptSet:
    """The prompt set ``<root or configs>/prompts/<name>.toml`` assembled over its pinned contexts (pin sha / size and
    the provenance block checked, row ids unique)."""
    return prompt_set_of(load_prompts(name, root=root))


def prompt_set_of(cfg: PromptSetConfig) -> PromptSet:
    """The prompt set of a loaded config (e.g. ``PlanContext.prompts[name]``), as :func:`load_prompt_set`."""
    man, _sha, rows = read_pin(cfg.contexts.pin, cfg.contexts.file)
    if man["provenance"] != to_dict(cfg.provenance):
        raise ValueError(f"data/{cfg.contexts.pin}: the pin's provenance differs from prompts/{cfg.name}.toml "
                         "[provenance]")
    out = tuple(assemble(cfg, r) for r in rows)
    if len({r.id for r in out}) != len(out):
        raise ValueError(f"prompt set {cfg.name!r}: duplicate row ids")
    return PromptSet(name=cfg.name, sha=prompt_sha(out), rows=out)


def split_rows(prompts: PromptSet, *, n_train: int, n_heldout: int) -> tuple[tuple[PromptRow, ...],
                                                                             tuple[PromptRow, ...]]:
    """(train rows, held-out rows): held-out = the first ``n_heldout`` rows, train = the next ``n_train``."""
    if n_heldout + n_train > len(prompts.rows):
        raise ValueError(f"prompt set {prompts.name}: {len(prompts.rows)} rows < {n_heldout} held-out + {n_train} "
                         "train")
    return prompts.rows[n_heldout: n_heldout + n_train], prompts.rows[:n_heldout]


def contexts_from_legacy(cfg: PromptSetConfig, rows: Sequence[Mapping[str, object]], head: str) -> list[dict]:
    """The contexts pin rows of legacy built rows ``{id, family, template, prefix}`` (``prefix`` = ``head`` + the user
    text; the pin build of SCHEMAS.md section 13): the context and the template's fill values are read back by matching
    the row's template under the assembly. Refuses a row the TOML does not reproduce."""
    out = []
    for r in rows:
        rid, family, prefix = str(r["id"]), str(r["family"]), str(r["prefix"])
        if not prefix.startswith(head):
            raise ValueError(f"legacy row {rid}: prefix does not open with the chat head")
        text = prefix[len(head):]
        t = {x.name: x for x in cfg.families[family].templates}[str(r["template"])]
        instr = re.escape(t.text)
        for f in _fields(t.text):
            instr = instr.replace(re.escape("{" + f + "}"), f"(?P<{f}>.+?)")
        pat = re.escape(cfg.assemble.template if t.text else cfg.assemble.empty_instruction)
        pat = pat.replace(re.escape("{context}"), "(?P<context>.+)").replace(re.escape("{instruction}"), instr)
        m = re.fullmatch(pat, text, re.DOTALL)
        if m is None:
            raise ValueError(f"legacy row {rid}: text does not match its {t.name!r} template")
        row = {"id": rid, "family": family, "context": m["context"], "fill": {f: m[f] for f in _fields(t.text)}}
        got = assemble(cfg, row)
        if got.context + got.instruction != text:
            raise ValueError(f"legacy row {rid}: prompts/{cfg.name}.toml does not reproduce it")
        out.append(row)
    return out
