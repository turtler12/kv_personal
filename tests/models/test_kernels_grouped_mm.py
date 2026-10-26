"""``kernels.isolated`` (checks in a fresh interpreter) and ``mla_dsa.bf16_experts`` (eager experts where torch's grouped
GEMM fails, e.g. B300), on CPU with a fake model and a stubbed decision."""

from __future__ import annotations

import types

import pytest
import torch
from torch import nn

from kvt.models import kernels, mla_dsa


def test_isolated_reports_exit_status() -> None:
    assert kernels.isolated("import sys; assert sys.argv[1] == 'cpu'", torch.device("cpu")) is None
    assert kernels.isolated("import sys; sys.exit('max error 3 > 1')", torch.device("cpu")) == "exit 1: max error 3 > 1"
    assert kernels.isolated("import time; time.sleep(5)", torch.device("cpu"), timeout=0.5).startswith("check timed out")


class _Model(nn.Module):
    """Parameters that claim to live on ``cuda:1``; experts implementation switchable like transformers'."""

    def __init__(self, impl: str) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(_experts_implementation=impl)

    def parameters(self, recurse: bool = True):  # type: ignore[override]
        return iter([types.SimpleNamespace(is_cuda=True, device=torch.device("cuda", 1))])

    def set_experts_implementation(self, impl: str) -> None:
        self.config._experts_implementation = impl


@pytest.mark.parametrize(("impl", "works", "want", "asked"), [
    ("grouped_mm", True, "grouped_mm", True),
    ("grouped_mm", False, "eager", True),
    ("eager", False, "eager", False),
])
def test_bf16_experts(monkeypatch: pytest.MonkeyPatch, impl: str, works: bool, want: str, asked: bool) -> None:
    seen: list[tuple[str, torch.device]] = []
    monkeypatch.setattr(kernels, "decide", lambda name, dev, check: seen.append((name, dev)) or works)
    m = _Model(impl)
    assert mla_dsa.bf16_experts(m) == want
    assert m.config._experts_implementation == want
    assert seen == ([("torch grouped_mm experts", torch.device("cuda", 1))] if asked else [])


def test_grouped_mm_check_runs_on_cpu() -> None:
    assert "_grouped_mm" in mla_dsa._GROUPED_MM_CHECK
    compile(mla_dsa._GROUPED_MM_CHECK, "<check>", "exec")
