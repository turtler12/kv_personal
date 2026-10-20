"""The ``traces`` protocol (critic #4; old ``kvt/task_stage2.py`` trace commands): the receiver's native rows on a
bench's task train / val splits, the inputs of task stage 2 (``TraceData.traces_eval``) and of the trace-target
controls.

* **Generation**: ``max_new = budget_first`` (the eval config writes it out: ``trace_tokens + 64`` for thinking-on
  benches, the bench's first-pass budget for thinking-off ones; ``kvt run --plan`` checks every consumer fits), the
  eval's thinking flag and sampling, seed ``EvalSpec.seed``, salt ``""``, NO retry, generated ids kept
  (``gen_ids``). Local HF only (the rows are trained on as generated).
* **Readers** for ``data/examples`` and the controls: :func:`load_traces` (traces rows: looped rows dropped, a
  missing row is an error) and :func:`load_target_rows` (a generate eval's rows on the task splits, first pass and
  retry merged: SFT ``eval_rows`` targets).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from kvt import paths
from kvt.config.keys import arm_fields, result_key
from kvt.config.schema import BackendId, EvalSpec, ModelSpec
from kvt.evals.base import ArmId, BenchItem, ItemSet, ResultRow
from kvt.evals.benches import bench as get_bench
from kvt.evals.generate import GenJob, RowContext, merge_retry, run_generate
from kvt.gen.base import Generator
from kvt.store.rowlog import read_with_shards

__all__ = ["load_target_rows", "load_traces", "receiver_arm", "result_path", "run_traces", "task_items"]

TaskPart = Literal["task_train", "task_val"]


def receiver_arm(receiver: ModelSpec) -> ArmId:
    """The arm traces / target rows are generated on: the receiver, native, local HF."""
    return ArmId(kind="native", label="native:receiver", model=receiver.name, backend=BackendId(kind="hf"))


def result_path(spec: EvalSpec, arm: ArmId, models: dict[str, ModelSpec], items: ItemSet, *,
                shard: int | None = None, root: Callable[[str], Path] = paths.hot) -> Path:
    """``results/<eval>/<arm segment>/<result_key>[.shard<i>].jsonl`` under ``root`` (hot by default)."""
    rkey = result_key(spec=spec, bench_version=get_bench(spec.bench).version, items=items,
                      arm=arm_fields(arm, models))
    return root(paths.result_rel(spec.id, arm.path_segment(), rkey, shard))


def task_items(spec: EvalSpec, part: TaskPart, n: int) -> list[BenchItem]:
    """The first ``n`` items of the bench's task split (the split's own order)."""
    items = list(get_bench(spec.bench).items(part, None))
    if n > len(items):
        raise ValueError(f"{spec.id}: {n} {part} items requested, the split has {len(items)}")
    return items[:n]


def _rows(spec: EvalSpec, receiver: ModelSpec, part: TaskPart) -> dict[str, ResultRow]:
    path = result_path(spec, receiver_arm(receiver), {receiver.name: receiver}, part)
    _, rows = read_with_shards(path)
    return {rid: ResultRow.from_json(r) for rid, r in rows.items()}


def load_traces(spec: EvalSpec, receiver: ModelSpec, part: TaskPart, *, n: int) -> Sequence[ResultRow]:
    """The traces rows of the first ``n`` items of ``part``, in item order, looped rows dropped (old
    ``task_stage2.load_trace_items``); an item without a row raises."""
    if spec.mode != "traces":
        raise ValueError(f"{spec.id} is not a traces eval")
    rows = _rows(spec, receiver, part)
    items = task_items(spec, part, n)
    missing = [it.id for it in items if f"{it.id}|first" not in rows]
    if missing:
        raise FileNotFoundError(f"{spec.id} {part}: {len(missing)} of {n} traces missing (first: {missing[0]})")
    return [r for r in (rows[f"{it.id}|first"] for it in items) if not r.looped]


def load_target_rows(spec: EvalSpec, receiver: ModelSpec, part: TaskPart, *, n: int) -> Sequence[ResultRow]:
    """A generate eval's receiver rows on the first ``n`` items of ``part``, first pass + retry merged, in item
    order (SFT ``eval_rows`` targets; consumers drop looped / unfinished rows); an item without a row raises."""
    if spec.mode != "generate":
        raise ValueError(f"{spec.id} is not a generate eval")
    merged = merge_retry(_rows(spec, receiver, part))
    items = task_items(spec, part, n)
    missing = [it.id for it in items if it.id not in merged]
    if missing:
        raise FileNotFoundError(f"{spec.id} {part}: {len(missing)} of {n} target rows missing (first: {missing[0]})")
    return [merged[it.id] for it in items]


def run_traces(ctx: RowContext, jobs: Sequence[GenJob], gen: Generator, *, stop_ids: frozenset[int],
               have: dict[str, ResultRow], sink: Callable[[ResultRow], None]) -> None:
    """Generate the missing traces rows (first pass only, ids kept)."""
    if ctx.spec.mode != "traces" or not ctx.keep_ids:
        raise ValueError(f"{ctx.spec.id}: the traces protocol keeps ids on a traces eval")
    if ctx.arm.backend.kind != "hf":
        raise ValueError(f"{ctx.spec.id}: traces are generated locally (ids are trained on as generated)")
    run_generate(ctx, jobs, gen, stop_ids=stop_ids, have=have, sink=sink, retry=False)
