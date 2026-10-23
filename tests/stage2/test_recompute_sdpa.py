"""Activation recompute re-enters the forward's SDPA priority (kvt.models.base.sdpa_checkpoint_context): a recompute
under another kernel order saves differently shaped tensors (CheckpointError, Gemma-4 stage 2 on H200, 2026-10-23)."""

from __future__ import annotations

import contextlib

import torch
from torch import nn

import kvt.models.base as base
from kvt.train.batching import recompute_layers


def test_recompute_runs_under_the_forward_sdpa_priority(monkeypatch) -> None:  # noqa: ANN001
    entered: list[bool] = []

    @contextlib.contextmanager
    def fake_first():  # noqa: ANN202
        entered.append(base._NO_CUDNN.get())
        yield

    monkeypatch.setattr(base, "sdpa_first", fake_first)
    lin = nn.Linear(4, 4)
    x = torch.randn(2, 4, requires_grad=True)
    with recompute_layers([lin], enabled=True), base.sdpa_no_cudnn():
        y = lin(x)
    assert entered == []                                    # the forward runs under the caller's own context
    y.square().sum().backward()                             # recompute in backward, outside every context
    assert entered == [True]                                # ... re-entered with the forward's no-cuDNN state
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_turn_mask_native_rows_stay_within_the_length() -> None:
    """mapped = "context" puts the instruction in ``cont`` (native rows): with supervise "both" the last native row
    predicts the tail's first token, so the supervised rows of a long turn must still be at most cont.length (the
    selfstudy puzzle row that failed _check_examples with 1025 > 1024 on 2026-10-23); native 0 is unchanged."""
    from types import SimpleNamespace

    from kvt.data.examples import turn_mask

    fmt = SimpleNamespace(split_turn=lambda turn, thinking: SimpleNamespace(closed=True, think=slice(0, 0),
                                                                             answer=slice(0, len(turn))))
    cont = SimpleNamespace(supervise="both", window="turn_prefix", length=16, mode="natural", on_unclosed="drop",
                           supervise_question=False)
    turn = list(range(100))
    for native in (0, 5):
        n, mask = turn_mask(cont, fmt, turn, thinking=False, native=native, tail=3, traces=False)
        rows = native + 3 + n
        got = sum(mask) if mask is not None else rows
        assert got <= cont.length, (native, got)
    assert turn_mask(cont, fmt, turn, thinking=False, native=0, tail=3, traces=False)[0] == 13     # unchanged
