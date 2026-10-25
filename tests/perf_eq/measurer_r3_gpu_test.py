"""Round-3 measurer fix: inside ``kvt.models.fuse.eager()`` (the engine's eager, non-graphed decode steps) every fused
piece runs its original eager code bit for bit, and the scope is restored on exit (CUDA only)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
DEV = "cuda:0"


def test_eager_scope_runs_the_original_code(tmp_path: Path) -> None:
    from kvt.models import fuse
    from kvt.models.base import Placement
    from kvt.models.gqa import GqaAdapter
    from tests.fixtures.tiny_models import build

    tiny = build("qwen3", tmp_path / "tiny")
    model = tiny.reference(torch.bfloat16).to(DEV)
    GqaAdapter.from_model(tiny.spec, model, {"": DEV}, Placement((DEV,)))
    fused = [m for m in model.modules() if "forward" in vars(m)]
    assert fused, "fuse_elementwise compiled nothing"
    with torch.no_grad():
        for mod in fused:
            width = next(p for p in mod.parameters()).shape[-1]   # RMSNorm weight [d] / MLP gate_proj [h, d]
            x = torch.randn(3, 5, width, device=DEV, dtype=torch.bfloat16)
            with fuse.eager():
                assert torch.equal(mod(x), type(mod).forward(mod, x))
        rope = getattr(sys.modules[type(model).__module__], "apply_rotary_pos_emb")
        q = torch.randn(1, 2, 5, 16, device=DEV, dtype=torch.bfloat16)
        cos, sin = torch.randn(1, 5, 16, device=DEV), torch.randn(1, 5, 16, device=DEV)
        with fuse.eager():
            got = rope(q, q, cos, sin)
        want = rope.__wrapped__(q, q, cos, sin)
        assert all(torch.equal(a, b) for a, b in zip(got, want, strict=True))
    with pytest.raises(RuntimeError), fuse.eager():
        raise RuntimeError
    assert fuse._EAGER == [False]
