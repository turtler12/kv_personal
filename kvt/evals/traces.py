"""Readers of the receiver's rows on a bench's task splits (critic #4; old ``kvt/task_stage2.py`` trace commands): the
inputs of task stage 2 (``TraceData.traces_eval``, a ``traces``-mode eval) and of the trace / eval-row target
controls. The rows are written by the eval step (``kvt.evals.run``) on the receiver's native arm, local HF.

* :func:`load_traces`: the first-pass traces rows of the first ``n`` items of a split, in item order; the row filters
  (looped, empty, out of budget) are the consumer's (``globals [traces]``, ``kvt.data.examples``).
* :func:`load_target_rows`: a generate eval's rows on the task splits, first pass and retry merged (SFT ``eval_rows``
  targets).

A missing row is an error (the traces step did not finish).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Literal

from kvt import paths
from kvt.config.keys import arm_fields, result_key
from kvt.config.schema import BackendId, EvalSpec, GlobalsConfig, ModelSpec
from kvt.evals.base import ArmId, BenchItem, ItemSet, ResultRow
from kvt.evals.benches import bench as get_bench
from kvt.evals.generate import merge_retry
from kvt.store.rowlog import read_with_shards

__all__ = ["load_target_rows", "load_traces", "receiver_arm", "result_path", "task_items"]

TaskPart = Literal["task_train", "task_val"]


def receiver_arm(receiver: ModelSpec) -> ArmId:
    """The arm traces / target rows are generated on: the receiver, native, local HF."""
    return ArmId(kind="native", label="native:receiver", model=receiver.name, backend=BackendId(kind="hf"))


def result_path(spec: EvalSpec, arm: ArmId, models: dict[str, ModelSpec], items: ItemSet, *, rules: GlobalsConfig,
                shard: int | None = None, root: Callable[[str], Path] = paths.hot) -> Path:
    """``results/<eval>/<arm segment>/<result_key>[.shard<i>].jsonl`` under ``root`` (hot by default)."""
    rkey = result_key(spec=spec, bench_version=get_bench(spec.bench).version, items=items,
                      arm=arm_fields(arm, models), sampling=models[arm.model].sampling, rules=rules)
    return root(paths.result_rel(spec.id, arm.path_segment(), rkey, shard))


def task_items(spec: EvalSpec, part: TaskPart, n: int, *, rules: GlobalsConfig) -> list[BenchItem]:
    """The first ``n`` items of the bench's task split (the split's own order)."""
    items = list(get_bench(spec.bench).items(part, prompt=spec.prompt, rules=rules))
    if n > len(items):
        raise ValueError(f"{spec.id}: {n} {part} items requested, the split has {len(items)}")
    return items[:n]


def _rows(spec: EvalSpec, receiver: ModelSpec, part: TaskPart, n: int, rules: GlobalsConfig,
          pick: Callable[[dict[str, ResultRow]], dict[str, ResultRow]]) -> list[ResultRow]:
    _, raw = read_with_shards(result_path(spec, receiver_arm(receiver), {receiver.name: receiver}, part, rules=rules))
    rows = pick({rid: ResultRow.from_json(r) for rid, r in raw.items()})
    items = task_items(spec, part, n, rules=rules)
    missing = [it.id for it in items if it.id not in rows]
    if missing:
        raise FileNotFoundError(f"{spec.id} {part}: {len(missing)} of {n} rows missing (first: {missing[0]})")
    return [rows[it.id] for it in items]


def load_traces(spec: EvalSpec, receiver: ModelSpec, part: TaskPart, *, n: int,
                rules: GlobalsConfig) -> Sequence[ResultRow]:
    """The traces rows of the first ``n`` items of ``part``, in item order (module doc)."""
    if spec.mode != "traces":
        raise ValueError(f"{spec.id} is not a traces eval")
    return _rows(spec, receiver, part, n, rules, lambda rows: {r.id: r for r in rows.values() if r.pass_ == "first"})


def load_target_rows(spec: EvalSpec, receiver: ModelSpec, part: TaskPart, *, n: int,
                     rules: GlobalsConfig) -> Sequence[ResultRow]:
    """A generate eval's receiver rows on the first ``n`` items of ``part``, first pass + retry merged, in item
    order (consumers drop looped / unfinished rows)."""
    if spec.mode != "generate":
        raise ValueError(f"{spec.id} is not a generate eval")
    return _rows(spec, receiver, part, n, rules, merge_retry)
