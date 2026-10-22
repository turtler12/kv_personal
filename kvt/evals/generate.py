"""Generate mode (old ``kvt.reason.run``): a first pass at ``budget_first`` and one out-of-budget retry at
``min(budget_retry, context_cap - prompt tokens)`` (``globals [evals]``), item sharding, and the retry merge. The
traces protocol is the first pass alone with the generated ids kept (``budget_retry`` None, local only).

* **Streams.** Row r of pass p samples from ``item_seed(EvalSpec.seed, item id, salt)`` with the eval's sampling
  profile (``EvalSpec.sampling`` of the decoding model's ``ModelSpec.sampling``): salt ``""`` for the first pass,
  ``"retry_of_max_new=<budget_first>"`` for the retry (old ``reason.py``), so the retry is an independent sample at
  the larger budget and neither depends on batching, slots or other items.
* **Rows.** ``ResultRow`` per (item, pass), ``rid`` = ``<id>|<pass>``. A row ends early on a loop when ``globals
  [loop].stop`` (``looped`` = out of budget and the tail repeats); out of budget = ``finish == "length"`` and not
  ``looped`` (``globals [evals].retry_on``); only those are retried. ``think_closed`` / ``think_tokens`` =
  ``ChatFormat.think_stats`` of the generated ids. Letter evals (``prompt.answer_pattern`` set) parse the answer in
  run exactly as their scorer re-parses it (``kvt.scoring.common.Reply``: the answer part after ``strip_think``, the
  eval's pattern) and a correct row must have stopped; free-text evals leave ``pred`` / ``correct`` to their scorer.
  ``gen_ids`` are kept when the rows are training targets (traces; generate rows on task splits, the ``eval_rows``
  SFT targets).
* **One stream.** A first pass that ends out of budget hands its retry back to the generator at once
  (:class:`GenPlan`), and :func:`run_plans` puts every eval of a step process into ONE generator call, so retries and
  the evals of an arm share one decode stream instead of each pass draining on its own. Rows depend only on their
  stream and logits, so this changes no row beyond float noise.
* **Shards.** :func:`shard_items` splits the eval's items into ``n_shards`` groups, keeping a document's questions
  together (old ``evaluate_benchmark.shard_rows``: groups largest-first to the least-loaded shard).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace

from kvt.config.schema import EvalSpec, GlobalsConfig, SamplingProfiles
from kvt.engine.base import SAMPLER, item_seed
from kvt.engine.padded import is_looping
from kvt.evals.base import ArmId, BenchItem, Pass, ResultRow
from kvt.evals.protocol import Prompt
from kvt.gen.base import Generator, GenRequest, GenResult
from kvt.gen.openrouter import SAMPLER as OPENROUTER_SAMPLER
from kvt.models.base import PrefixProvider
from kvt.models.chat import ChatFormat
from kvt.scoring.common import Reply

__all__ = ["GenJob", "GenPlan", "RowContext", "make_row", "merge_retry", "out_of_budget", "retry_budget", "retry_salt",
           "run_plans", "shard_items"]

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class GenJob:
    """One item to generate: its prompt and the arm's document prefix (None: the whole prompt is prefilled)."""

    item: BenchItem
    prompt: Prompt
    prefix: PrefixProvider | None


@dataclass(frozen=True)
class RowContext:
    """What turns a GenResult into a ResultRow: the eval, the arm, the globals, the decoding model's chat format
    (bound to its tokenizer) and sampling profiles, and whether generated ids are kept."""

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
    """``min(budget_retry, context_cap - prompt tokens)`` (old ``reason.CONTEXT_CAP`` rule)."""
    assert spec.budget_retry is not None
    cap = rules.evals.context_cap
    budget = min(spec.budget_retry, cap - prompt_tokens)
    if budget < 1:
        raise ValueError(f"{spec.id}: a {prompt_tokens}-token prompt leaves no retry budget under {cap}")
    return budget


def out_of_budget(row: ResultRow) -> bool:
    """Ran out of ``max_new`` without a stop token and without looping (old outcome ``out_of_budget``)."""
    return row.finish == "length" and not row.looped


def make_row(ctx: RowContext, job: GenJob, res: GenResult, pass_: Pass, max_new: int) -> ResultRow:
    """The ResultRow of one finished generation (module doc)."""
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
                     sampler=SAMPLER if ctx.arm.backend.kind == "hf" else OPENROUTER_SAMPLER, served=dict(res.served))


def _request(ctx: RowContext, job: GenJob, pass_: Pass, max_new: int, stop_ids: frozenset[int]) -> GenRequest:
    spec = ctx.spec
    salt = "" if pass_ == "first" else retry_salt(spec)
    assert spec.sampling is not None
    return GenRequest(row_id=f"{job.item.id}|{pass_}", prompt_ids=job.prompt.ids,
                      messages=({"role": "user", "content": job.prompt.user},), thinking=job.prompt.thinking,
                      max_new=max_new, sampling=getattr(ctx.sampling, spec.sampling),
                      seed=item_seed(spec.seed, job.item.id, salt), stop_ids=stop_ids, prefix=job.prefix,
                      stop_loops=ctx.rules.loop.stop)


class GenPlan:
    """One eval's generate work: the first pass of every job without a ``first`` row in ``have`` and (the eval has a
    retry budget) the retry of every out-of-budget first pass without a ``retry`` row. A first pass that ends out of
    budget returns its retry to the generator at once (:meth:`on_result`), so retries run in the same stream as the
    remaining first passes instead of in a second, draining pass. Each new row goes to ``sink`` as it finishes;
    ``on_done`` runs once every request of the plan has finished (its rows are complete). Jobs should be ordered by
    document (prefix reuse)."""

    def __init__(self, ctx: RowContext, jobs: Sequence[GenJob], *, stop_ids: frozenset[int],
                 have: Mapping[str, ResultRow], sink: Callable[[ResultRow], None],
                 on_done: Callable[[], None] = lambda: None) -> None:
        assert ctx.spec.budget_first is not None
        self.ctx, self.stop_ids, self.have, self.sink, self.on_done = ctx, stop_ids, have, sink, on_done
        self.by_id = {j.item.id: j for j in jobs}
        self.tag = ""            # row-id prefix when several plans share one generator call
        self.open = 0            # requests handed out and not finished yet
        self.retries = [r for j in jobs if (f := have.get(f"{j.item.id}|first")) is not None
                        and (r := self._retry(j, f)) is not None]
        self.firsts = [self._request(j, "first", ctx.spec.budget_first) for j in jobs
                       if f"{j.item.id}|first" not in have]

    def _request(self, job: GenJob, pass_: Pass, max_new: int) -> GenRequest:
        self.open += 1
        req = _request(self.ctx, job, pass_, max_new, self.stop_ids)
        return replace(req, row_id=self.tag + req.row_id) if self.tag else req

    def _retry(self, job: GenJob, first: ResultRow) -> GenRequest | None:
        spec = self.ctx.spec
        if spec.budget_retry is None or not out_of_budget(first) or f"{job.item.id}|retry" in self.have:
            return None
        return self._request(job, "retry", retry_budget(spec, len(job.prompt.ids), self.ctx.rules))

    def on_result(self, res: GenResult) -> list[GenRequest]:
        """Write the row of ``res``; returns its retry when this first pass ran out of budget."""
        spec = self.ctx.spec
        item_id, pass_ = res.row_id.removeprefix(self.tag).rsplit("|", 1)
        job = self.by_id[item_id]
        follow: list[GenRequest] = []
        if res.finish == "error" or res.error is not None:
            log.warning("%s %s: generation failed (%s); the row stays pending", spec.id, res.row_id, res.error)
        else:
            assert spec.budget_first is not None
            mx = spec.budget_first if pass_ == "first" else retry_budget(spec, len(job.prompt.ids), self.ctx.rules)
            row = make_row(self.ctx, job, res, pass_, mx)   # type: ignore[arg-type]
            self.sink(row)
            retry = self._retry(job, row) if pass_ == "first" else None
            follow = [retry] if retry is not None else []
        self.open -= 1
        if not self.open:
            self.on_done()
        return follow


def run_plans(plans: Sequence[GenPlan], gen: Generator) -> None:
    """Run every plan in ONE generator call (module doc): retries of stored first passes first (the longest rows),
    then the first passes, plans with the larger first-pass budget first. Several plans get row-id prefixes so their
    items never collide; a plan with nothing to run is done at once."""
    for i, p in enumerate(plans):
        if len(plans) > 1:
            p.tag = f"{i}:"
            p.retries = [replace(r, row_id=p.tag + r.row_id) for r in p.retries]
            p.firsts = [replace(r, row_id=p.tag + r.row_id) for r in p.firsts]
        if not p.open:
            p.on_done()
    by_tag = {p.tag: p for p in plans}

    def route(res: GenResult) -> list[GenRequest]:
        return by_tag[res.row_id.split(":", 1)[0] + ":" if len(plans) > 1 else ""].on_result(res)

    order = sorted(plans, key=lambda p: -(p.ctx.spec.budget_first or 0))
    reqs = [r for p in plans for r in p.retries] + [r for p in order for r in p.firsts]
    if reqs:
        gen.run(reqs, route, done=frozenset())


def merge_retry(rows: Mapping[str, ResultRow]) -> dict[str, ResultRow]:
    """item id -> the effective row: the retry row when the first pass ran out of budget and a retry exists, else the
    first-pass row (old ``reason.merge_retry``). Items without a first pass are left out."""
    out: dict[str, ResultRow] = {}
    for row in rows.values():
        if row.pass_ != "first":
            continue
        retry = rows.get(f"{row.id}|retry")
        out[row.id] = retry if retry is not None and out_of_budget(row) else row
    return out


def shard_items(items: Sequence[BenchItem], n_shards: int) -> list[list[BenchItem]]:
    """``n_shards`` disjoint item groups, each in the original order; a document's items (same context) stay in one
    shard; groups go largest-first to the least-loaded shard, ties in first-seen order (old ``shard_rows``)."""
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
