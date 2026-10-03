from __future__ import annotations

import gc
import importlib.util
from pathlib import Path
from typing import Any
import weakref


HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location("retry_v3_train_core", HERE / "train_core.py")
assert SPEC is not None and SPEC.loader is not None
core = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(core)


class _Cuda:
    def __init__(self, calls: list[str]) -> None:
        self.calls = calls

    def synchronize(self) -> None:
        self.calls.append("cuda.synchronize")

    def empty_cache(self) -> None:
        self.calls.append("cuda.empty_cache")


class _Torch:
    def __init__(self, calls: list[str]) -> None:
        self.cuda = _Cuda(calls)


def test_lifetime_barrier_exact_order(monkeypatch: Any) -> None:
    calls: list[str] = []
    monkeypatch.setattr(gc, "collect", lambda: calls.append("gc.collect"))
    core.post_update_lifetime_barrier(_Torch(calls))
    assert calls == list(core.POST_UPDATE_LIFETIME_BARRIER)


def test_train_loop_drops_case_refs_before_every_barrier(monkeypatch: Any) -> None:
    schedule = [
        {"step": step, "block": 1, "case_id": f"case-{step:03d}"}
        for step in range(1, 129)
    ]
    live: list[tuple[weakref.ReferenceType[Any], ...]] = []
    barrier_count = 0

    class Value:
        pass

    def load_step(record: Any) -> tuple[Any, Any, Any]:
        values = (Value(), Value(), Value())
        live.append(tuple(weakref.ref(value) for value in values))
        return values

    def train_step(*_args: Any) -> dict[str, float]:
        return {"loss": 1.0, "pre_clip_grad_norm": 2.0}

    def barrier(_torch: Any) -> None:
        nonlocal barrier_count
        assert all(reference() is None for reference in live[-1])
        barrier_count += 1

    seen: list[int] = []
    monkeypatch.setattr(core, "train_step", train_step)
    monkeypatch.setattr(core, "post_update_lifetime_barrier", barrier)
    summary = core.train_128(
        object(), object(), schedule, load_step, object(), object(),
        lambda row: seen.append(row["step"]),
    )

    assert seen == list(range(1, 129))
    assert barrier_count == 128
    assert summary["post_update_lifetime_barriers"] == 128
    assert summary["post_update_lifetime_barrier"] == list(
        core.POST_UPDATE_LIFETIME_BARRIER
    )
