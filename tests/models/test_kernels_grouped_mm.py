"""``kernels.isolated`` (checks in a fresh interpreter) and ``mla_dsa.bf16_experts`` (transformers' ``torch.mm``
fallback where torch's grouped GEMM fails, e.g. B300), on CPU with a fake model and a stubbed decision."""

from __future__ import annotations

import types

import pytest
import torch
from torch import nn

from kvt.models import kernels, mla_dsa


def test_isolated_reports_exit_status() -> None:
    assert kernels.isolated("import sys; assert sys.argv[1] == 'cpu'", torch.device("cpu")) is None
    why = kernels.isolated("import sys; sys.exit('max error 3 > 1')", torch.device("cpu"))
    assert why == "exit 1: max error 3 > 1"
    slow = kernels.isolated("import time; time.sleep(5)", torch.device("cpu"), timeout=0.5)
    assert slow is not None and slow.startswith("check timed out")


class _Model(nn.Module):
    """Parameters that claim to live on ``cuda:1``."""

    def __init__(self, impl: str) -> None:
        super().__init__()
        self.config = types.SimpleNamespace(_experts_implementation=impl)

    def parameters(self, recurse: bool = True):  # type: ignore[override]
        return iter([types.SimpleNamespace(is_cuda=True, device=torch.device("cuda", 1))])


@pytest.mark.parametrize(("impl", "works", "falls_back", "asked"), [
    ("grouped_mm", True, False, True),
    ("grouped_mm", False, True, True),
    ("eager", False, False, False),
])
def test_bf16_experts(monkeypatch: pytest.MonkeyPatch, impl: str, works: bool, falls_back: bool, asked: bool) -> None:
    moe = pytest.importorskip("transformers.integrations.moe")
    seen: list[tuple[str, torch.device]] = []

    def decide(name: str, dev: torch.device, check: object) -> bool:
        seen.append((name, dev))
        kernels._VERDICTS[kernels._key(name, dev)] = None if works else "fails"
        return works

    monkeypatch.setattr(kernels, "_VERDICTS", {})
    monkeypatch.setattr(kernels, "decide", decide)
    monkeypatch.setattr(moe, "_can_use_grouped_mm", lambda input, weight, offs: True)
    mla_dsa._grouped_mm_where_it_works.cache_clear()
    try:
        assert mla_dsa.bf16_experts(_Model(impl)) is falls_back
        assert seen == ([(mla_dsa.GROUPED_MM, torch.device("cuda", 1))] if asked else [])
        on = types.SimpleNamespace(device=torch.device("cuda", 1))
        other = types.SimpleNamespace(device=torch.device("cuda", 0))
        assert moe._can_use_grouped_mm(on, None, None) is not falls_back
        assert moe._can_use_grouped_mm(other, None, None) is True
    finally:
        mla_dsa._grouped_mm_where_it_works.cache_clear()


def test_grouped_mm_check_runs_on_cpu() -> None:
    assert "_grouped_mm" in mla_dsa._GROUPED_MM_CHECK
    compile(mla_dsa._GROUPED_MM_CHECK, "<check>", "exec")
