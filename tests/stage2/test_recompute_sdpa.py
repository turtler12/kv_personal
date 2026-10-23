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
