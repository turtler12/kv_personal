"""Answer sets ``policy/<receiver>/<answers_key>/{header.json, index_map.json, rows.jsonl}``: the receiver's own
turns to a pinned prompt set, the stored continuations of a stage-2 recipe.

The header is immutable once written; seed indices only ever gain entries (rows never move); only missing rows are
generated (resumable), seeded first from matching rows of other stored sets (:func:`reuse_rows`)."""

from __future__ import annotations

import contextlib
import json
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from kvt import paths
from kvt.config import keys
from kvt.config.schema import BackendId, GlobalsConfig, ModelSpec, ReaskConfig, Sampling
from kvt.data.base import PromptRow
from kvt.dist import tp
from kvt.engine.base import item_seed
from kvt.gen.base import ANSWERS_FORMAT, AnswerRow, AnswerSetHeader, Generator, GenRequest, GenResult
from kvt.models import chat
from kvt.models.thinking import prompt_row_thinking
from kvt.pipeline.status import Progress
from kvt.store.atomic import read_json, write_json_atomic
from kvt.store.rowlog import RowLog, read_rowlog

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

__all__ = ["PROMPT_ORDER", "REUSED", "ROWS_FORMAT", "answers_dir", "ensure_answers", "extend_seed_index", "flag_key",
           "header_from_json", "plan_header", "prompt_ids", "read_answers", "read_header", "read_index_map",
           "request_messages", "reuse_rows", "seed_rule"]

ROWS_FORMAT = "kvt-answers-rows-v1"
PROMPT_ORDER = "prompt_order"
REUSED = "reused_from"           # served key of a row taken from another stored set (:func:`reuse_rows`)
_UNCHECKED = frozenset({"created", "notes"})   # header fields a re-planned header may differ in


# ------------------------------------------------------------------------------------------------- rules
def flag_key(thinking: bool) -> Literal["think", "nothink"]:
    return "think" if thinking else "nothink"


def seed_rule(backend: BackendId) -> dict[str, object]:
    """The header seed rule: the local item stream, or the provider seed derived from it."""
    if backend.kind == "hf":
        return {"fn": "item_seed", "seed": 0, "item_id": "str(seed_index)", "salt": ""}
    return {"fn": "provider", "request_seed": "item_seed(0, str(seed_index)) % (2**31 - 1)"}


def prompt_ids(header: AnswerSetHeader, row: PromptRow, tok: PreTrainedTokenizerBase, *, thinking: bool,
               fmt: chat.ChatFormat | None = None) -> tuple[int, ...]:
    """Prompt ids of a row: ``head_for(thinking)`` + user text, then the assistant-open tail of its thinking flag; a
    chat row renders its real prior turns + the instruction as a new user turn."""
    fmt = fmt or chat.chat_format(header.chat, header.chat_options)
    tail = tuple(header.tail_ids[flag_key(thinking)])
    if row.history:
        ids, _split = chat.conversation_ids(fmt, tok, row.history, row.instruction, thinking=thinking)
        if tuple(ids[len(ids) - len(tail):]) != tail:
            raise ValueError(f"prompt row {row.id}: its chat prompt does not end with the header's tail ids")
        return tuple(ids)
    return tuple(chat.user_ids(fmt, tok, row.context + row.instruction, thinking=thinking)) + tail


def request_messages(row: PromptRow) -> tuple[dict[str, str], ...]:
    """The chat messages an API backend receives for a row: its prior turns (``history``) + the user text."""
    return (*(m.as_api() for m in row.history), {"role": "user", "content": row.context + row.instruction})


# ------------------------------------------------------------------------------------------------- header
def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def plan_header(receiver: ModelSpec, backend: BackendId, *, prompt_set: str, prompt_sha: str, cap: int,
                index_rule: str, rules: GlobalsConfig, tok: PreTrainedTokenizerBase | None = None) -> AnswerSetHeader:
    """The header (and so the answers_key) of an answer set; deterministic. ``tok`` defaults to the pinned tokenizer."""
    sampling = {flag_key(t): receiver.sampling.for_thinking(t) for t in (True, False)}
    if tok is None:
        from kvt.models.registry import load_tokenizer

        tok = load_tokenizer(receiver)
    fmt = chat.for_spec(receiver)
    tails = {flag_key(t): tuple(chat.tail_ids(fmt, tok, t)) for t in (True, False)}
    short = {k: len(v) for k, v in tails.items() if len(v) >= cap}
    if short:
        raise ValueError(f"cap {cap} leaves no turn tokens after the tail ({short})")
    stop = tuple(sorted(chat.stop_ids(fmt, tok)))
    rule = seed_rule(backend)
    ident = backend.identity()
    key = keys.answers_key(receiver=receiver, prompt_sha=prompt_sha, cap=cap, thinking_rule=receiver.thinking,
                           stop_ids=stop, seed_rule=rule, index_rule=index_rule, backend=ident, rules=rules)
    return AnswerSetHeader(format=ANSWERS_FORMAT, receiver=receiver.name, receiver_identity=receiver.identity(),
                           prompt_set=prompt_set, prompt_sha=prompt_sha, cap=cap, sampling=sampling,
                           thinking_rule=receiver.thinking, chat=receiver.chat,
                           chat_options=dict(receiver.chat_options), tail_ids=tails, stop_ids=stop, seed_rule=rule,
                           index_rule=index_rule, backend=ident, answers_key=key, notes=(), created=_now())


def answers_dir(header: AnswerSetHeader) -> Path:
    """The set's directory on hot disk (pushed to durable by relpath)."""
    return paths.hot(paths.policy_rel(header.receiver, header.answers_key))


def header_from_json(d: Mapping[str, object]) -> AnswerSetHeader:
    names = {f.name for f in fields(AnswerSetHeader)}
    if set(d) != names:
        raise ValueError(f"answer-set header fields {sorted(set(d) ^ names)} differ from the schema")
    v = dict(d)
    v["sampling"] = {k: Sampling(**s) for k, s in v["sampling"].items()}          # type: ignore[union-attr]
    v["tail_ids"] = {k: tuple(t) for k, t in v["tail_ids"].items()}               # type: ignore[union-attr]
    v["stop_ids"] = tuple(v["stop_ids"])                                          # type: ignore[arg-type]
    v["notes"] = tuple(v["notes"])                                                # type: ignore[arg-type]
    return AnswerSetHeader(**v)                                                   # type: ignore[arg-type]


def read_header(receiver: str, answers_key: str) -> AnswerSetHeader:
    return header_from_json(read_json(paths.hot(paths.answers_header_rel(receiver, answers_key))))  # type: ignore[arg-type]


def _write_or_check_header(header: AnswerSetHeader) -> AnswerSetHeader:
    """Write the header of a new set; for an existing set check it plans identically and return the stored one."""
    path = paths.hot(paths.answers_header_rel(header.receiver, header.answers_key))
    planned = keys.plain(header)
    if not path.exists():
        write_json_atomic(path, planned)
        return header
    stored = read_json(path)
    assert isinstance(stored, dict)
    diff = sorted(k for k in planned if k not in _UNCHECKED and stored.get(k) != planned[k])
    if diff:
        raise ValueError(f"{path}: the stored header differs from the planned one in {diff}")
    return header_from_json(stored)


# ------------------------------------------------------------------------------------------------- seed indices
def read_index_map(header: AnswerSetHeader) -> dict[str, int]:
    """row id -> seed index of the set ({} for a new set)."""
    path = paths.hot(paths.answers_index_rel(header.receiver, header.answers_key))
    if not path.exists():
        return {}
    data = read_json(path)
    assert isinstance(data, dict)
    if data.get("rule") != header.index_rule:
        raise ValueError(f"{path}: index rule {data.get('rule')!r} != header {header.index_rule!r}")
    return {str(k): int(v) for k, v in data["seed_index"].items()}


def extend_seed_index(existing: Mapping[str, int], row_ids: Sequence[str]) -> dict[str, int]:
    """``existing`` plus the rows of ``row_ids`` it lacks, numbered ``max(existing) + 1, ...`` in order (0 if empty)."""
    out = dict(existing)
    nxt = max(out.values(), default=-1) + 1
    for rid in row_ids:
        if rid not in out:
            out[rid] = nxt
            nxt += 1
    return out


def _merge_index(header: AnswerSetHeader, seed_index: Mapping[str, int]) -> dict[str, int]:
    have = read_index_map(header)
    changed = {k: (have[k], v) for k, v in seed_index.items() if k in have and have[k] != v}
    if changed:
        raise ValueError(f"seed indices of existing rows never change: {dict(list(changed.items())[:5])}")
    merged = {**have, **{k: int(v) for k, v in seed_index.items()}}
    if len(set(merged.values())) != len(merged):
        raise ValueError("seed indices must be unique within a set")
    if merged != have:
        write_json_atomic(paths.hot(paths.answers_index_rel(header.receiver, header.answers_key)),
                          {"rule": header.index_rule, "seed_index": merged})
    return merged


# ------------------------------------------------------------------------------------------------- generation
def _rows_log(header: AnswerSetHeader) -> RowLog:
    return RowLog(paths.hot(paths.answers_rows_rel(header.receiver, header.answers_key)),
                  {"format": ROWS_FORMAT, "answers_key": header.answers_key})


class _Discard:
    """The rows log of a TP rank other than 0: rank 0's present rows, every append dropped."""

    def __init__(self, present: frozenset[str]) -> None:
        self._present = present

    def present(self) -> frozenset[str]:
        return self._present

    def rows(self) -> dict[str, Mapping[str, object]]:
        return {}

    def append(self, row: Mapping[str, object]) -> bool:
        return row.get("rid") not in self._present


MAX_REFUSED_SHARE = 0.005
"""An endpoint may refuse at most this share of a set's rows (provider error / content filter after its retries);
those rows are recorded in ``refused.json`` and left out of stage 2, more fails the step."""


def read_refused(header: AnswerSetHeader) -> dict[str, str]:
    """The rows the set's endpoint refused (row id -> reason; empty when none)."""
    path = paths.hot(paths.answers_refused_rel(header.receiver, header.answers_key))
    return json.loads(path.read_text()) if path.exists() else {}


def ensure_answers(header: AnswerSetHeader, prompts: Sequence[PromptRow], seed_index: Mapping[str, int], *,
                   receiver: ModelSpec, generator: Generator, tok: PreTrainedTokenizerBase,
                   reask: ReaskConfig) -> None:
    """Generate the missing rows of ``prompts`` with ``generator`` one row at a time (resumable, extendable); failed
    rows are never written and the call raises after the pass, unless they are endpoint refusals within
    :data:`MAX_REFUSED_SHARE` (recorded in ``refused.json``). ``seed_index`` must cover every prompt row."""
    if dict(keys.plain(generator.backend.identity())) != dict(keys.plain(header.backend)):
        raise ValueError(f"generator backend {generator.backend.spec_str()} is not the set's backend {header.backend}")
    if receiver.name != header.receiver or keys.plain(receiver.identity()) != keys.plain(header.receiver_identity):
        raise ValueError(f"model {receiver.name} is not the set's receiver {header.receiver}")
    missing = [p.id for p in prompts if p.id not in seed_index]
    if missing:
        raise ValueError(f"no seed index for {len(missing)} prompt rows (e.g. {missing[:3]})")
    main = tp.is_main     # TP: rank 0 writes, every rank generates the rows it lacks
    header = tp.agree_obj(_write_or_check_header(header) if main else None)
    index = tp.agree_obj(_merge_index(header, {p.id: seed_index[p.id] for p in prompts}) if main else None)
    fmt = chat.chat_format(header.chat, header.chat_options)
    remote = generator.backend.kind == "openrouter"
    with _rows_log(header) if main else contextlib.nullcontext() as rows_log:
        present = tp.agree_obj(rows_log.present() if main else None)
        todo = [p for p in prompts if p.id not in present]
        flags = {p.id: prompt_row_thinking(p.thinking, receiver, generator.backend, None) for p in todo}
        pids = {p.id: prompt_ids(header, p, tok, thinking=flags[p.id], fmt=fmt) for p in todo}
        if todo:                     # restore what other stored sets already hold, generate the rest
            if main:
                reuse_rows(header, {rid: (ids, flags[rid]) for rid, ids in pids.items()}, rows_log, tok)
            present = tp.agree_obj(rows_log.present() if main else None)
            todo = [p for p in todo if p.id not in present]
        log = rows_log if main else _Discard(present)
        if remote:
            _bind_openrouter(generator, header, log)
        budget: dict[str, int] = {}
        reqs: dict[str, GenRequest] = {}
        for p in todo:
            flag = flags[p.id]
            budget[p.id] = header.cap - len(header.tail_ids[flag_key(flag)])
            reqs[p.id] = GenRequest(
                row_id=p.id, prompt_ids=pids[p.id], messages=request_messages(p), thinking=flag,
                max_new=budget[p.id], sampling=header.sampling[flag_key(flag)], seed=item_seed(0, str(index[p.id])),
                stop_ids=frozenset(header.stop_ids), strict_prompt_ids=True)
        collect = _Collector(log, reqs, budget, index, tok, cut_extra=reask.cut_extra if remote else None)
        batch = list(reqs.values())
        rounds = reask.cut_rounds if remote else 0
        with Progress(f"answers {header.receiver} {header.answers_key}", len(batch), enabled=main) as collect.progress:
            for last in [False] * rounds + [True]:
                if not batch:
                    break
                collect.last = last
                generator.run(batch, collect, done=frozenset())
                batch, collect.again = collect.again, []
        failed = collect.failed
    refused = {rid: why for rid, why in failed.items() if remote and not why.startswith("budget-cut")}
    allowed = bool(failed) and len(refused) == len(failed) and len(refused) <= MAX_REFUSED_SHARE * len(prompts)
    if main:
        path = paths.hot(paths.answers_refused_rel(header.receiver, header.answers_key))
        if allowed:
            write_json_atomic(path, dict(sorted(refused.items())))
            logging.getLogger(__name__).warning(
                "answer set %s: %d of %d rows refused by the endpoint, left out of stage 2: %s", header.answers_key,
                len(refused), len(prompts), refused)
        elif not failed:
            path.unlink(missing_ok=True)
    if failed and not allowed:
        raise RuntimeError(f"{len(failed)} answer rows failed (a rerun resumes them), e.g. "
                           f"{dict(list(failed.items())[:3])}")


def _stored_sets(header: AnswerSetHeader) -> list[tuple[AnswerSetHeader, Path]]:
    """Every OTHER answer set of ``header``'s receiver with its rows file: hot first, then durable."""
    out: list[tuple[AnswerSetHeader, Path]] = []
    seen = {header.answers_key}
    for where in (paths.hot, paths.durable):
        try:
            policy = where(paths.policy_rel(header.receiver, header.answers_key)).parent
            heads = sorted(policy.glob("*/header.json")) if policy.is_dir() else []
        except (paths.RootNotSet, OSError):
            continue
        for head in heads:
            rows = head.parent / "rows.jsonl"
            if head.parent.name in seen or not rows.is_file():
                continue
            seen.add(head.parent.name)
            out.append((header_from_json(read_json(head)), rows))   # type: ignore[arg-type]
    return out


def reuse_rows(header: AnswerSetHeader, want: Mapping[str, tuple[Sequence[int], bool]], log: RowLog,
               tok: PreTrainedTokenizerBase) -> dict[str, int]:
    """Seed ``header``'s set with matching rows (same receiver, chat format, sampling, ``prompt_sha`` and flag) of other
    stored sets, each used once; returns source answers_key -> rows taken."""
    left: dict[tuple[str, bool], list[str]] = {}
    for rid, (ids, flag) in want.items():
        left.setdefault((keys.h16(list(ids)), flag), []).append(rid)
    same = (keys.plain(header.receiver_identity), header.chat, dict(header.chat_options), tuple(header.stop_ids))
    taken: dict[str, int] = {}
    for other, rows_path in _stored_sets(header):
        if (keys.plain(other.receiver_identity), other.chat, dict(other.chat_options), tuple(other.stop_ids)) != same:
            continue
        _, rows = read_rowlog(rows_path)
        for r in rows.values():
            row = AnswerRow(**{**r, "ids": tuple(r["ids"])})   # type: ignore[arg-type]
            fk = flag_key(row.thinking)
            rids = left.get((row.prompt_sha, row.thinking))
            if not rids or keys.plain(other.sampling.get(fk)) != keys.plain(header.sampling[fk]):
                continue
            budget = header.cap - len(header.tail_ids[fk])
            if len(row.ids) > budget:
                row = replace(row, ids=row.ids[:budget], text=tok.decode(row.ids[:budget], skip_special_tokens=False),
                              finish="length", gen_tokens=budget, reasoning=None, content=None)
            elif row.finish != "stop" and len(row.ids) < budget:
                continue                                    # cut below this set's budget: not this set's turn
            rid = rids.pop(0)
            log.append(keys.plain(replace(row, rid=rid, served={**row.served, REUSED: other.answers_key,
                                                                  "reused_rid": row.rid})))
            taken[other.answers_key] = taken.get(other.answers_key, 0) + 1
    if taken:
        path = paths.hot(paths.answers_header_rel(header.receiver, header.answers_key))
        stored = read_json(path)
        assert isinstance(stored, dict)
        notes = [*stored.get("notes", ()), *(f"reused {n} rows of answer set {k} (same receiver, chat format, "
                                             f"sampling and generation-prompt sha)" for k, n in taken.items())]
        write_json_atomic(path, {**stored, "notes": notes})
        log.flush()
    return taken


class _Collector:
    """The sink of one answer-set pass: stores finished rows, records failures, queues budget-cut re-asks."""

    def __init__(self, log: RowLog, reqs: dict[str, GenRequest], budget: Mapping[str, int],
                 index: Mapping[str, int], tok: PreTrainedTokenizerBase, *, cut_extra: int | None) -> None:
        self.log, self.reqs, self.budget, self.index, self.tok = log, reqs, budget, index, tok
        self.cut_extra = cut_extra
        self.failed: dict[str, str] = {}
        self.again: list[GenRequest] = []
        self.last = False
        self.progress: Progress | None = None

    def __call__(self, r: GenResult) -> None:
        req, cap = self.reqs[r.row_id], self.budget[r.row_id]
        if r.finish == "error":
            self.failed[r.row_id] = r.error or "error"
            return
        ids, finish = list(r.ids), r.finish
        if len(ids) > cap:
            ids, finish = ids[:cap], "length"
        if finish == "length" and len(ids) < cap:   # the provider's budget ran out before the cap in our tokens
            if self.cut_extra is not None and not self.last:
                self.reqs[r.row_id] = replace(req, max_new=req.max_new + self.cut_extra)
                self.again.append(self.reqs[r.row_id])
            else:
                self.failed[r.row_id] = f"budget-cut turn of {len(ids)} < {cap} tokens"
            return
        self.failed.pop(r.row_id, None)
        if self.progress is not None:
            self.progress.add(1, len(ids))
        self.log.append(keys.plain(AnswerRow(
            rid=r.row_id, seed_index=self.index[r.row_id], prompt_sha=keys.h16(list(req.prompt_ids)),
            thinking=req.thinking, ids=tuple(ids), text=self.tok.decode(ids, skip_special_tokens=False),
            finish=finish, prompt_tokens=r.prompt_tokens, gen_tokens=len(ids), served=dict(r.served),
            reasoning=r.reasoning, content=r.content)))


def _bind_openrouter(generator: Generator, header: AnswerSetHeader, log: RowLog) -> None:
    """Point an OpenRouter generator at this set: every paid row flushed at once, the served pin of the stored rows."""
    from kvt.gen.openrouter import DRIFT_KEYS, OpenRouterGenerator

    if not isinstance(generator, OpenRouterGenerator):
        return
    log.flush_rows = 1
    first = next((r for r in log.rows().values() if REUSED not in (r.get("served") or {})), None)   # its own rows
    if first is not None and generator.served_pin is None:
        served = first.get("served") or {}
        assert isinstance(served, dict)
        generator.served_pin = {k: str(served.get(k)) for k in DRIFT_KEYS}


# ------------------------------------------------------------------------------------------------- reading
def read_answers(header: AnswerSetHeader) -> dict[str, AnswerRow]:
    """Every stored row of the set, by row id (file order)."""
    path = paths.hot(paths.answers_rows_rel(header.receiver, header.answers_key))
    if not path.exists():
        return {}
    head, rows = read_rowlog(path)
    if head.get("format") != ROWS_FORMAT or head.get("answers_key") != header.answers_key:
        raise ValueError(f"{path}: header {head} does not belong to answer set {header.answers_key}")
    return {rid: AnswerRow(**{**r, "ids": tuple(r["ids"])}) for rid, r in rows.items()}   # type: ignore[arg-type]
