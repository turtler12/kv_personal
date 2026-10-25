"""The gated delta rule's fast-backward probe under TP (gloo, CPU): agreement only in ``gated_delta.probe``, never from
a lazily-reached grad call, so ranks that reach their first grad call at different points stay in lockstep."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import pytest

from tests.tp.launch import spawn


def _fake(name: str, bad: bool) -> None:
    """Replace ``name`` in the Qwen3.5 modeling module by a Dispatch whose fast kernel is the reference (x 1.5 if bad)."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as M

    from kvt.models import gated_delta

    ref = gated_delta.reference(getattr(M, name))

    def fast(*a: Any, **k: Any) -> Any:
        o, s = ref(*a, **k)
        return (o * 1.5 if bad else o), s

    fast.__wrapped__ = ref  # type: ignore[attr-defined]
    setattr(M, name, gated_delta.Dispatch(name, fast))


def _setup(rank: int, bad_rank: int | None) -> Any:
    import torch

    from kvt.models import gated_delta

    gated_delta._FAST_BWD.clear()
    for name in (gated_delta.CHUNK, gated_delta.RECURRENT):
        _fake(name, rank == bad_rank)
    torch.manual_seed(0)
    return gated_delta


def _grad_call(d: Callable[..., Any]) -> None:
    import torch

    q, k, v = (torch.randn(1, 8, 2, 16) for _ in range(3))
    g, beta = -torch.rand(1, 8, 2), torch.rand(1, 8, 2)
    s0 = torch.zeros(1, 2, 16, 16, requires_grad=True)
    o, _ = d(q, k, v, g=g, beta=beta, initial_state=s0, output_final_state=True, use_qk_l2norm_in_kernel=True)
    o.sum().backward()


def lazy_rank(rank: int) -> tuple[int, bool]:
    """Rank 0 alone makes a grad call before any probe; then every rank meets in one agree_min."""
    from kvt.dist import tp

    gd = _setup(rank, None)
    if rank == 0:
        _grad_call(gd.chunk())
    return tp.agree_min(10 + rank), gd.fast_backward(gd.chunk(), gd.torch.device("cpu"))


def probe_rank(rank: int) -> tuple[bool, bool, bool, int]:
    """Rank 1's fast kernel is wrong: the agreed probe picks the reference on every rank, for both kernels."""
    from kvt.dist import tp

    gd = _setup(rank, 1)
    cpu = gd.torch.device("cpu")
    ok = gd.probe(cpu)
    return ok, gd.fast_backward(gd.chunk(), cpu), gd.fast_backward(gd.recurrent(), cpu), tp.agree_min(5)


@pytest.fixture(autouse=True)
def _short_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("KVT_TP_TIMEOUT_S", "60")   # a collective mismatch fails fast instead of hanging


def test_lazy_grad_call_issues_no_collective() -> None:
    got = spawn(lazy_rank, 2, "gloo", threads=2)
    assert [m for m, _ in got] == [10, 10]
    assert [fast for _, fast in got] == [False, False]   # unprobed under TP: the reference


def test_probe_agrees_over_ranks() -> None:
    got = spawn(probe_rank, 2, "gloo", threads=2)
    assert got == [(False, False, False, 5)] * 2
