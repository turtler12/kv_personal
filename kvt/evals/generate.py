"""Generate mode (old ``kvt.reason.run``): a first pass at ``budget_first`` and one out-of-budget retry at
``min(budget_retry, context_cap - prompt tokens)``, item sharding, and the retry merge. The traces protocol
(``kvt/evals/traces.py``) is the first pass alone with the generated ids kept.

* **Streams.** Row r of pass p samples from ``item_seed(EvalSpec.seed, item id, salt)``: salt ``""`` for the first
  pass, ``"retry_of_max_new=<budget_first>"`` for the retry (old ``reason.py``), so the retry is an independent sample at
  the larger budget and neither depends on batching, slots or other items.
* **Rows.** ``ResultRow`` per (item, pass), ``rid`` = ``<id>|<pass>``. Out of budget = ``finish == "length"`` and not
  ``looped`` (a looping row ends early, old ``is_looping``); only those are retried. ``think_closed`` /
  ``think_tokens`` follow the decoding model's chat format (old ``reason.run``: tokens before the format's think-close
  marker; a format without a reasoning block has 0). Letter benches parse and check the answer in run; free-text
  benches leave ``pred`` / ``correct`` to their scorer. ``gen_ids`` are kept when the rows are training targets
  (traces; generate rows on task splits, the ``eval_rows`` SFT targets).
* **Shards.** :func:`shard_items` splits the eval's items into ``n_shards`` groups, keeping a document's questions
  together (old ``evaluate_benchmark.shard_rows``: groups largest-first to the least-loaded shard).
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

from kvt.config.schema import EvalSpec
from kvt.engine.base import SAMPLER, item_seed
from kvt.engine.padded import is_looping
from kvt.evals.base import ArmId, BenchItem, Pass, ResultRow
from kvt.evals.benches.core import BenchBase
from kvt.evals.benches.extract import final_part
from kvt.evals.protocol import Prompt
from kvt.gen.base import Generator, GenRequest, GenResult
from kvt.gen.openrouter import SAMPLER as OPENROUTER_SAMPLER
from kvt.models.base import PrefixProvider
from kvt.models.chat import ChatFormat, encode

__all__ = ["EvalGenRequest", "GenJob", "RowContext", "make_row", "merge_retry", "out_of_budget", "retry_budget",
           "retry_salt", "run_generate", "shard_items"]

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class EvalGenRequest(GenRequest):
    """A GenRequest that ends a looping row early (old eval behaviour). ``stop_loops`` is requested on GenRequest
    itself (scratchpads/cleanup/ifc_F-gen.md #1); the engines already read it."""

    stop_loops: bool = True


@dataclass(frozen=True)
class GenJob:
    """One item to generate: its prompt and the arm's document prefix (None: the whole prompt is prefilled)."""

    item: BenchItem
    prompt: Prompt
    prefix: PrefixProvider | None


@dataclass(frozen=True)
class RowContext:
    """What turns a GenResult into a ResultRow: the eval, the arm, the bench (extract / check), the decoding model's
    chat format and tokenizer, and whether generated ids are kept."""

    spec: EvalSpec
    arm: ArmId
    bench: BenchBase
    fmt: ChatFormat
    tok: object
    keep_ids: bool


def retry_salt(spec: EvalSpec) -> str:
    return f"retry_of_max_new={spec.budget_first}"


def retry_budget(spec: EvalSpec, prompt_tokens: int) -> int:
    """``min(budget_retry, context_cap - prompt tokens)`` (old ``reason.CONTEXT_CAP`` rule)."""
    assert spec.budget_retry is not None
    budget = min(spec.budget_retry, spec.context_cap - prompt_tokens)
    if budget < 1:
        raise ValueError(f"{spec.id}: a {prompt_tokens}-token prompt leaves no retry budget under {spec.context_cap}")
    return budget


def out_of_budget(row: ResultRow) -> bool:
    """Ran out of ``max_new`` without a stop token and without looping (old outcome ``out_of_budget``)."""
    return row.finish == "length" and not row.looped


def _think(ctx: RowContext, text: str, n_gen: int) -> tuple[bool, int]:
    close = ctx.fmt.think_close
    if not close:
        return False, 0
    i = text.find(close)
    if i < 0:
        return False, n_gen
    return True, len(encode(ctx.tok, text[:i]))  # type: ignore[arg-type]


def make_row(ctx: RowContext, job: GenJob, res: GenResult, pass_: Pass, max_new: int) -> ResultRow:
    """The ResultRow of one finished generation (module doc)."""
    finished = res.finish == "stop"
    ids = tuple(int(i) for i in res.ids)
    looped = res.finish == "length" and is_looping(list(ids))
    closed, think_tokens = _think(ctx, res.text, len(ids))
    pred: str | None = None
    correct: bool | None = None
    if ctx.bench.kind == "letter":
        pred = ctx.bench.extract(final_part(res.text, ctx.fmt)) if finished else None
        correct = bool(finished and ctx.bench.check(pred, job.item))
    return ResultRow(id=job.item.id, doc=job.item.doc, arm=ctx.arm.label, pass_=pass_, pred=pred,
                     gold=job.item.gold or None, correct=correct, score=None, finish=res.finish, looped=looped,
                     think_closed=closed, think_tokens=think_tokens, gen_tokens=len(ids),
                     prompt_tokens=res.prompt_tokens, context_tokens=job.prompt.context_len, max_new=max_new,
                     text=res.text, gen_ids=ids if ctx.keep_ids else None, option_nll=None, option_mass=None,
                     sampler=SAMPLER if ctx.arm.backend.kind == "hf" else OPENROUTER_SAMPLER, served=dict(res.served))


def _request(ctx: RowContext, job: GenJob, pass_: Pass, max_new: int, stop_ids: frozenset[int]) -> EvalGenRequest:
    salt = "" if pass_ == "first" else retry_salt(ctx.spec)
    return EvalGenRequest(row_id=f"{job.item.id}|{pass_}", prompt_ids=job.prompt.ids,
                          messages=({"role": "user", "content": job.prompt.user},), thinking=job.prompt.thinking,
                          max_new=max_new, sampling=ctx.spec.sampling, seed=item_seed(ctx.spec.seed, job.item.id, salt),
                          stop_ids=stop_ids, prefix=job.prefix)


def _run_pass(ctx: RowContext, gen: Generator, jobs: Sequence[tuple[GenJob, int]], pass_: Pass,
              stop_ids: frozenset[int], sink: Callable[[ResultRow], None]) -> dict[str, ResultRow]:
    by_rid = {f"{j.item.id}|{pass_}": (j, mx) for j, mx in jobs}
    reqs = [_request(ctx, j, pass_, mx, stop_ids) for j, mx in jobs]
    out: dict[str, ResultRow] = {}

    def on_result(res: GenResult) -> None:
        job, mx = by_rid[res.row_id]
        if res.finish == "error" or res.error is not None:
            log.warning("%s %s: generation failed (%s); the row stays pending", ctx.spec.id, res.row_id, res.error)
            return
        row = make_row(ctx, job, res, pass_, mx)
        out[row.rid] = row
        sink(row)

    if reqs:
        gen.run(reqs, on_result, done=frozenset())
    return out


def run_generate(ctx: RowContext, jobs: Sequence[GenJob], gen: Generator, *, stop_ids: frozenset[int],
                 have: Mapping[str, ResultRow], sink: Callable[[ResultRow], None], retry: bool = True) -> None:
    """Generate the first pass of every job without a ``first`` row in ``have``, then (``retry`` and the eval has a
    retry budget) the retry of every out-of-budget first pass without a ``retry`` row. Each new row goes to ``sink``
    as it finishes. Jobs should be ordered by document (prefix reuse)."""
    spec = ctx.spec
    assert spec.budget_first is not None
    first = [(j, spec.budget_first) for j in jobs if f"{j.item.id}|first" not in have]
    rows = dict(have)
    rows.update(_run_pass(ctx, gen, first, "first", stop_ids, sink))
    if not retry or spec.budget_retry is None:
        return
    todo = []
    for j in jobs:
        r = rows.get(f"{j.item.id}|first")
        if r is not None and out_of_budget(r) and f"{j.item.id}|retry" not in rows:
            todo.append((j, retry_budget(spec, len(j.prompt.ids))))
    _run_pass(ctx, gen, todo, "retry", stop_ids, sink)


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
