"""Answer sets ``policy/<receiver>/<answers_key>/{header.json, index_map.json, rows.jsonl, _raw/}`` (SCHEMAS.md
section 4): the receiver's own turns to a pinned prompt set, the stored continuations of a stage-2 recipe.

* **Header** (:func:`plan_header`): receiver identity, prompt set + sha, the generation ``cap`` (tail + turn tokens;
  separate from the trained length, which stage 2 truncates to), sampling per thinking flag, the thinking rule
  (``ModelSpec.thinking``), chat format, tail and stop ids, the seed rule and the backend. Immutable once written:
  a later run must plan the identical header (``created`` / ``notes`` aside).
* **Rows**: row r is the receiver's turn after ``user_ids(head + context + "\\n\\n" + instruction) + tail_ids(flag)``,
  ``flag`` = the row's thinking flag under the rule (toggle: the prompt row's own flag; always / never: on / off),
  sampled with ``sampling[flag]`` for at most ``cap - len(tail_ids[flag])`` tokens (stop id kept) from the item stream
  ``item_seed(0, str(seed_index[r]))`` (local) or with that value ``% (2**31 - 1)`` as the provider seed (OpenRouter;
  provider-side sampling, recorded). Loops are kept (on-policy text, old ``stop_loops=False``).
* **Seed indices** (``index_map.json``, critic #8): row id -> int, written atomically, only ever GAINS entries; an
  existing entry never changes and indices are unique. New sets use ``"prompt_order"`` (the row's position in the
  prompt set); extending any set gives the new rows ``max(seed_index) + 1, + 2, ...`` in prompt order
  (:func:`extend_seed_index`), so rows never move and migrated legacy sets keep their legacy fit order.
* **Resume / extend** (:func:`ensure_answers`): only rows missing from ``rows.jsonl`` are generated, one row at a time
  (RowLog flushes; OpenRouter raw replies are kept per row under ``_raw/`` and reused). Extending a set with more
  prompt rows keeps its key. Failed rows are never written; the call raises after the pass so a rerun resumes them.
  An OpenRouter turn cut by the provider's budget that re-tokenises SHORTER than the budget without a stop id is
  re-asked with 64 more API tokens (old ``or_native policy --rows ... --max-tokens cap+64``, now automatic) and cut.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from kvt import paths
from kvt.config import keys
from kvt.config.schema import BackendId, ModelSpec, Sampling
from kvt.data.base import PromptRow
from kvt.engine.base import item_seed
from kvt.gen.base import ANSWERS_FORMAT, AnswerRow, AnswerSetHeader, Generator, GenRequest, GenResult
from kvt.models import chat
from kvt.store.atomic import read_json, write_json_atomic
from kvt.store.rowlog import RowLog, read_rowlog

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

__all__ = ["PROMPT_ORDER", "ROWS_FORMAT", "answers_dir", "ensure_answers", "extend_seed_index", "flag_key",
           "header_from_json", "plan_header", "prompt_ids", "read_answers", "read_header", "read_index_map",
           "seed_rule", "thinking_of", "user_content"]

ROWS_FORMAT = "kvt-answers-rows-v1"
PROMPT_ORDER = "prompt_order"
REASK_EXTRA = 64        # extra API tokens per re-ask of a budget-cut turn that re-tokenises short
REASK_ROUNDS = 3
_UNCHECKED = frozenset({"created", "notes"})   # header fields a re-planned header may differ in


# ------------------------------------------------------------------------------------------------- rules
def thinking_of(rule: str, row_thinking: bool) -> bool:
    """A prompt row's thinking flag under the receiver's rule (toggle: the row's own; always: on; never: off)."""
    if rule == "toggle":
        return bool(row_thinking)
    if rule in ("always", "never"):
        return rule == "always"
    raise ValueError(f"unknown thinking rule {rule!r}")


def flag_key(thinking: bool) -> Literal["think", "nothink"]:
    return "think" if thinking else "nothink"


def seed_rule(backend: BackendId) -> dict[str, object]:
    """The header seed rule: the local item stream, or the provider seed derived from it (SCHEMAS.md section 4)."""
    if backend.kind == "hf":
        return {"fn": "item_seed", "seed": 0, "item_id": "str(seed_index)", "salt": ""}
    return {"fn": "provider", "request_seed": "item_seed(0, str(seed_index)) % (2**31 - 1)"}


def user_content(row: PromptRow) -> str:
    """The user turn of a prompt row: context + blank line + instruction (the old self-study prefix layout); the
    context alone when the row has no instruction."""
    return row.context + "\n\n" + row.instruction if row.instruction else row.context


def prompt_ids(header: AnswerSetHeader, row: PromptRow, tok: PreTrainedTokenizerBase,
               fmt: chat.ChatFormat | None = None) -> tuple[int, ...]:
    """Prompt ids of a row: head + content in one piece, then the assistant-open tail of its thinking flag."""
    fmt = fmt or chat.chat_format(header.chat, header.chat_options)
    flag = flag_key(thinking_of(header.thinking_rule, row.thinking))
    return tuple(chat.user_ids(fmt, tok, user_content(row))) + tuple(header.tail_ids[flag])


# ------------------------------------------------------------------------------------------------- header
def _now() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def plan_header(receiver: ModelSpec, backend: BackendId, *, prompt_set: str, prompt_sha: str, cap: int,
                sampling: Mapping[str, Sampling], index_rule: str,
                tok: PreTrainedTokenizerBase | None = None) -> AnswerSetHeader:
    """The header (and so the answers_key) of an answer set; deterministic. ``cap`` / ``sampling`` = the consuming
    recipe's ``SelfStudyData.answers_cap`` / ``answers_sampling``. ``tok`` = the receiver tokenizer (default: the
    pinned one, tokenizer files only); tail and stop ids come from the receiver's chat format."""
    if backend.endpoint is not None and backend.endpoint.legacy:
        raise ValueError(f"endpoint {backend.endpoint.name} is legacy: no new answer set may use it")
    if set(sampling) != {"think", "nothink"}:
        raise ValueError(f"sampling keys must be think and nothink, got {sorted(sampling)}")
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
    key = keys.answers_key(receiver=receiver, prompt_set=prompt_set, prompt_sha=prompt_sha, cap=cap,
                           sampling=sampling, thinking_rule=receiver.thinking, stop_ids=stop, seed_rule=rule,
                           backend=ident)
    return AnswerSetHeader(format=ANSWERS_FORMAT, receiver=receiver.name, receiver_identity=receiver.identity(),
                           prompt_set=prompt_set, prompt_sha=prompt_sha, cap=cap, sampling=dict(sampling),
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
    """``existing`` plus the rows of ``row_ids`` it lacks, numbered ``max(existing) + 1, ...`` in order (from 0 for
    an empty map: a new ``prompt_order`` set given its prompt rows in order)."""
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


def ensure_answers(header: AnswerSetHeader, prompts: Sequence[PromptRow], seed_index: Mapping[str, int], *,
                   generator: Generator, tok: PreTrainedTokenizerBase) -> None:
    """Generate the missing rows of ``prompts`` with ``generator`` (whose backend must be ``header.backend``), one row
    at a time (resumable, extendable). ``tok`` = the receiver tokenizer (chat prompt ids; OpenRouter text is
    re-tokenised with it). Prompt rows carry their text so an OpenRouter generator gets the chat messages.
    ``seed_index`` must cover every prompt row (:func:`extend_seed_index`)."""
    if dict(keys.plain(generator.backend.identity())) != dict(keys.plain(header.backend)):
        raise ValueError(f"generator backend {generator.backend.spec_str()} is not the set's backend {header.backend}")
    missing = [p.id for p in prompts if p.id not in seed_index]
    if missing:
        raise ValueError(f"no seed index for {len(missing)} prompt rows (e.g. {missing[:3]})")
    header = _write_or_check_header(header)
    index = _merge_index(header, {p.id: seed_index[p.id] for p in prompts})
    fmt = chat.chat_format(header.chat, header.chat_options)
    remote = generator.backend.kind == "openrouter"
    with _rows_log(header) as log:
        present = log.present()
        todo = [p for p in prompts if p.id not in present]
        if remote:
            _bind_openrouter(generator, header, log)
        budget: dict[str, int] = {}
        reqs: dict[str, GenRequest] = {}
        for p in todo:
            flag = thinking_of(header.thinking_rule, p.thinking)
            ids = prompt_ids(header, p, tok, fmt)
            budget[p.id] = header.cap - len(header.tail_ids[flag_key(flag)])
            reqs[p.id] = GenRequest(
                row_id=p.id, prompt_ids=ids, messages=({"role": "user", "content": user_content(p)},),
                thinking=flag, max_new=budget[p.id], sampling=header.sampling[flag_key(flag)],
                seed=item_seed(0, str(index[p.id])), stop_ids=frozenset(header.stop_ids), strict_prompt_ids=True)
        collect = _Collector(log, reqs, budget, index, tok, reask=remote)
        batch = list(reqs.values())
        for last in [False] * REASK_ROUNDS + [True]:
            if not batch:
                break
            collect.last = last
            generator.run(batch, collect, done=frozenset())
            batch, collect.again = collect.again, []
        failed = collect.failed
    if failed:
        raise RuntimeError(f"{len(failed)} answer rows failed (a rerun resumes them), e.g. "
                           f"{dict(list(failed.items())[:3])}")


class _Collector:
    """The sink of one answer-set pass: stores finished rows, records failures, queues budget-cut re-asks."""

    def __init__(self, log: RowLog, reqs: dict[str, GenRequest], budget: Mapping[str, int],
                 index: Mapping[str, int], tok: PreTrainedTokenizerBase, *, reask: bool) -> None:
        self.log, self.reqs, self.budget, self.index, self.tok, self.reask = log, reqs, budget, index, tok, reask
        self.failed: dict[str, str] = {}
        self.again: list[GenRequest] = []
        self.last = False

    def __call__(self, r: GenResult) -> None:
        req, cap = self.reqs[r.row_id], self.budget[r.row_id]
        if r.finish == "error":
            self.failed[r.row_id] = r.error or "error"
            return
        ids, finish = list(r.ids), r.finish
        if len(ids) > cap:
            ids, finish = ids[:cap], "length"
        if finish == "length" and len(ids) < cap:   # the provider's budget ran out before the cap in our tokens
            if self.reask and not self.last:
                self.reqs[r.row_id] = replace(req, max_new=req.max_new + REASK_EXTRA)
                self.again.append(self.reqs[r.row_id])
            else:
                self.failed[r.row_id] = f"budget-cut turn of {len(ids)} < {cap} tokens"
            return
        self.failed.pop(r.row_id, None)
        self.log.append(keys.plain(AnswerRow(
            rid=r.row_id, seed_index=self.index[r.row_id], prompt_sha=keys.h16(list(req.prompt_ids)),
            thinking=req.thinking, ids=tuple(ids), text=self.tok.decode(ids, skip_special_tokens=False),
            finish=finish, prompt_tokens=r.prompt_tokens, gen_tokens=len(ids), served=dict(r.served))))


def _bind_openrouter(generator: Generator, header: AnswerSetHeader, log: RowLog) -> None:
    """Point an OpenRouter generator at this set: raw replies under ``_raw/`` and the served pin of the stored rows."""
    from kvt.gen.openrouter import DRIFT_KEYS, OpenRouterGenerator

    if not isinstance(generator, OpenRouterGenerator):
        return
    generator.raw_path = lambda rid: paths.hot(paths.answers_raw_rel(header.receiver, header.answers_key, rid))
    first = next(iter(log.rows().values()), None)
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
    out = {}
    for rid, r in rows.items():
        out[rid] = AnswerRow(rid=rid, seed_index=int(r["seed_index"]), prompt_sha=str(r["prompt_sha"]),   # type: ignore[arg-type]
                             thinking=bool(r["thinking"]), ids=tuple(r["ids"]), text=str(r["text"]),        # type: ignore[arg-type]
                             finish=r["finish"], prompt_tokens=int(r["prompt_tokens"]),                     # type: ignore[arg-type]
                             gen_tokens=int(r["gen_tokens"]), served=dict(r["served"]))                    # type: ignore[arg-type]
    return out
