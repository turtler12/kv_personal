"""Generate mode: a first pass at ``budget_first``, one out-of-budget retry at ``budget_retry``, sharding, retry merge.

Row r of pass p samples from ``item_seed(EvalSpec.seed, item id, salt)`` (retry salt distinct), so rows never depend
on batching or other items. Every eval of a step runs in ONE generator call (:func:`run_plans`); retries join the
stream at once. An item too long for the backend gets one terminal ``too_long`` row. Traces = the first pass, ids kept.
"""

from __future__ import annotations

import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

from kvt.config.schema import EvalSpec, GlobalsConfig, SamplingProfiles
from kvt.engine.base import SAMPLER, item_seed
from kvt.engine.padded import is_looping
from kvt.evals.base import ArmId, BenchItem, Pass, ResultRow
from kvt.evals.lengths import item_length
from kvt.evals.protocol import Prompt
from kvt.gen.base import Generator, GenRequest, GenResult
from kvt.gen.openrouter import SAMPLER as OPENROUTER_SAMPLER
from kvt.models.base import PrefixProvider
from kvt.models.chat import ChatFormat
from kvt.scoring.common import Reply

__all__ = ["TOO_LONG", "GenJob", "GenPlan", "RowContext", "make_row", "merge_retry", "out_of_budget", "retry_budget",
           "retry_salt", "run_plans", "shard_items", "too_long_error", "too_long_row"]

log = logging.getLogger(__name__)
TOO_LONG = "too_long"
"""The finish of an item whose request exceeds its backend's context: terminal, unscored, excluded for every arm."""
_TOO_LONG_ERROR = re.compile(r"maximum (?:context|model) length", re.I)


@dataclass(frozen=True)
class GenJob:
    """One item to generate: its prompt and the arm's document prefix (None: the whole prompt is prefilled)."""

    item: BenchItem
    prompt: Prompt
    prefix: PrefixProvider | None


@dataclass(frozen=True)
class RowContext:
    """What turns a GenResult into a ResultRow (``fmt`` = the decoding model's bound chat format)."""

    spec: EvalSpec
    arm: ArmId
    rules: GlobalsConfig
    fmt: ChatFormat
    sampling: SamplingProfiles
    keep_ids: bool

    @property
    def reply(self) -> Reply | None:
        """The in-run answer rule of a letter eval (None for free text)."""
        t = self.spec.prompt
        if t.answer_pattern is None:
            return None
        return Reply(fmt=self.fmt, thinking=self.spec.thinking, after_think=self.spec.score_after_think,
                     answer_pattern=t.answer_pattern, boxed_fallback=t.boxed_fallback)


def retry_salt(spec: EvalSpec) -> str:
    return f"retry_of_max_new={spec.budget_first}"


def retry_budget(spec: EvalSpec, prompt_tokens: int, rules: GlobalsConfig) -> int:
    """``budget_retry``, never clipped (items run only when it fits their window)."""
    assert spec.budget_retry is not None
    return spec.budget_retry


def out_of_budget(row: ResultRow) -> bool:
    """Ran out of ``max_new`` without a stop token and without looping."""
    return row.finish == "length" and not row.looped


def too_long_error(error: str | None) -> bool:
    """A backend refused the request as longer than its context (OpenRouter's or vLLM's message)."""
    return bool(error) and _TOO_LONG_ERROR.search(error or "") is not None


def too_long_row(ctx: RowContext, job: GenJob, pass_: Pass, max_new: int) -> ResultRow:
    """The terminal row of an item too long for the backend: no text, no score."""
    return ResultRow(id=job.item.id, doc=job.item.doc, arm=ctx.arm.label, pass_=pass_, pred=None,
                     gold=job.item.gold or None, correct=None, score=None, finish=TOO_LONG, looped=False,
                     think_closed=False, think_tokens=0, gen_tokens=0, prompt_tokens=len(job.prompt.ids),
                     context_tokens=job.prompt.context_len, max_new=max_new, text=None, gen_ids=None, option_nll=None,
                     option_mass=None, sampler=None, served={})


def make_row(ctx: RowContext, job: GenJob, res: GenResult, pass_: Pass, max_new: int) -> ResultRow:
    """The ResultRow of one finished generation; letter evals parse ``pred`` exactly as their scorer does."""
    finished = res.finish == "stop"
    ids = tuple(int(i) for i in res.ids)
    looped = res.finish == "length" and is_looping(ids, ctx.rules.loop)
    closed, think_tokens = ctx.fmt.think_stats(ids)
    pred: str | None = None
    correct: bool | None = None
    reply = ctx.reply
    if reply is not None:
        text = reply.cut(res.text, closed=closed) if finished else None
        pred = None if text is None else reply.letter(text)
        correct = pred is not None and pred == job.item.gold
    return ResultRow(id=job.item.id, doc=job.item.doc, arm=ctx.arm.label, pass_=pass_, pred=pred,
                     gold=job.item.gold or None, correct=correct, score=None, finish=res.finish, looped=looped,
                     think_closed=closed, think_tokens=think_tokens, gen_tokens=len(ids),
                     prompt_tokens=res.prompt_tokens, context_tokens=job.prompt.context_len, max_new=max_new,
                     text=res.text, gen_ids=ids if ctx.keep_ids else None, option_nll=None, option_mass=None,
                     sampler=res.sampler or (SAMPLER if ctx.arm.backend.kind == "hf" else OPENROUTER_SAMPLER),
                     served=dict(res.served))


def _request(ctx: RowContext, job: GenJob, pass_: Pass, max_new: int, stop_ids: frozenset[int]) -> GenRequest:
    spec = ctx.spec
    salt = "" if pass_ == "first" else retry_salt(spec)
    assert spec.sampling is not None
    return GenRequest(row_id=f"{job.item.id}|{pass_}", prompt_ids=job.prompt.ids,
                      messages=job.prompt.messages, thinking=job.prompt.thinking,
                      max_new=max_new, sampling=getattr(ctx.sampling, spec.sampling),
                      seed=item_seed(spec.seed, job.item.id, salt), stop_ids=stop_ids, prefix=job.prefix,
                      stop_loops=ctx.rules.loop.stop)


class GenPlan:
    """One eval's missing first passes and retries; each row goes to ``sink``, ``on_done`` runs when all finished.
    Jobs needing more than ``limit`` tokens (prompt + largest decode) get ``too_long`` rows, written after the served
    rows (an OpenRouter file's pin comes from its first row). Order jobs by document (prefix reuse)."""

    def __init__(self, ctx: RowContext, jobs: Sequence[GenJob], *, stop_ids: frozenset[int],
                 have: Mapping[str, ResultRow], sink: Callable[[ResultRow], None],
                 on_done: Callable[[], None] = lambda: None, limit: int | None = None) -> None:
        assert ctx.spec.budget_first is not None
        self.ctx, self.stop_ids, self.have, self.sink, self.on_done = ctx, stop_ids, have, sink, on_done
        self.by_id = {j.item.id: j for j in jobs}
        self.tag = ""            # row-id prefix when several plans share one generator call
        self.open = 0            # requests in flight
        self.late: list[ResultRow] = []
        long = {j.item.id for j in jobs if limit is not None and item_length(ctx.spec, j.prompt).need > limit}
        self.retries = [r for j in jobs if (f := have.get(f"{j.item.id}|first")) is not None
                        and (r := self._retry(j, f, j.item.id in long)) is not None]
        self.firsts = [r for j in jobs if f"{j.item.id}|first" not in have
                       and (r := self._request(j, "first", ctx.spec.budget_first, j.item.id in long)) is not None]

    def _request(self, job: GenJob, pass_: Pass, max_new: int, long: bool = False) -> GenRequest | None:
        """The request of ``job``'s pass, or None when it is too long (its ``too_long`` row is queued)."""
        if long:
            self.late.append(too_long_row(self.ctx, job, pass_, max_new))
            return None
        self.open += 1
        req = _request(self.ctx, job, pass_, max_new, self.stop_ids)
        return replace(req, row_id=self.tag + req.row_id) if self.tag else req

    def _retry(self, job: GenJob, first: ResultRow, long: bool = False) -> GenRequest | None:
        spec = self.ctx.spec
        if spec.budget_retry is None or not out_of_budget(first) or f"{job.item.id}|retry" in self.have:
            return None
        return self._request(job, "retry", retry_budget(spec, len(job.prompt.ids), self.ctx.rules), long)

    def close(self) -> None:
        """Write the queued ``too_long`` rows, then run ``on_done`` (every request has its row)."""
        for row in self.late:
            self.sink(row)
        self.late = []
        self.on_done()

    def on_result(self, res: GenResult) -> list[GenRequest]:
        """Write the row of ``res``; returns its retry when this first pass ran out of budget."""
        spec = self.ctx.spec
        item_id, pass_ = res.row_id.removeprefix(self.tag).rsplit("|", 1)
        job = self.by_id[item_id]
        follow: list[GenRequest] = []
        assert spec.budget_first is not None
        mx = spec.budget_first if pass_ == "first" else retry_budget(spec, len(job.prompt.ids), self.ctx.rules)
        if res.finish == "error" and too_long_error(res.error):
            log.warning("%s %s: the backend refused it as too long (%s); a too_long row", spec.id, res.row_id,
                        res.error)
            self.late.append(too_long_row(self.ctx, job, pass_, mx))   # type: ignore[arg-type]
        elif res.finish == "error" or res.error is not None:
            log.warning("%s %s: generation failed (%s); the row stays pending", spec.id, res.row_id, res.error)
        else:
            row = make_row(self.ctx, job, res, pass_, mx)   # type: ignore[arg-type]
            self.sink(row)
            retry = self._retry(job, row) if pass_ == "first" else None
            follow = [retry] if retry is not None else []
        self.open -= 1
        if not self.open:
            self.close()
        return follow


def run_plans(plans: Sequence[GenPlan], gen: Generator) -> None:
    """Run every plan in ONE generator call: stored retries first, then first passes by descending budget."""
    for i, p in enumerate(plans):
        if len(plans) > 1:
            p.tag = f"{i}:"
            p.retries = [replace(r, row_id=p.tag + r.row_id) for r in p.retries]
            p.firsts = [replace(r, row_id=p.tag + r.row_id) for r in p.firsts]
        if not p.open:
            p.close()
    by_tag = {p.tag: p for p in plans}

    def route(res: GenResult) -> list[GenRequest]:
        return by_tag[res.row_id.split(":", 1)[0] + ":" if len(plans) > 1 else ""].on_result(res)

    order = sorted(plans, key=lambda p: -(p.ctx.spec.budget_first or 0))
    reqs = [r for p in plans for r in p.retries] + [r for p in order for r in p.firsts]
    if reqs:
        gen.run(reqs, route, done=frozenset())


def merge_retry(rows: Mapping[str, ResultRow]) -> dict[str, ResultRow]:
    """item id -> the retry row when the first pass ran out of budget and a retry exists, else the first-pass row."""
    out: dict[str, ResultRow] = {}
    for row in rows.values():
        if row.pass_ != "first":
            continue
        retry = rows.get(f"{row.id}|retry")
        out[row.id] = retry if retry is not None and out_of_budget(row) else row
    return out


def shard_items(items: Sequence[BenchItem], n_shards: int) -> list[list[BenchItem]]:
    """``n_shards`` disjoint item groups in original order; a document's items stay together (largest-first)."""
    if n_shards < 1:
        raise ValueError("n_shards >= 1")
    keys = [it.context if it.context else f"\0{i}" for i, it in enumerate(items)]
    sizes: dict[str, int] = {}
    for k in keys:
        sizes[k] = sizes.get(k, 0) + 1
    load, owner = [0] * n_shards, {}
    for k in sorted(sizes, key=lambda g: -sizes[g]):
        target = min(range(n_shards), key=lambda s: (load[s], s))
        load[target] += sizes[k]
        owner[k] = target
    return [[it for it, k in zip(items, keys, strict=True) if owner[k] == s] for s in range(n_shards)]
