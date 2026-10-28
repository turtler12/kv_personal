"""File-backed host moment sums (``$KVT_MOMENTS_MMAP``) equal the in-memory ones."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from stage1_helpers import context, docset, gqa_pair

from kvt.stats import moments as mom


def test_mmap_sums_equal_memory_sums(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src, tgt = gqa_pair()
    plain = context(src, tgt, docset(4, 2), tmp_path / "a").moments()
    monkeypatch.setenv(mom.MMAP_ENV, str(tmp_path / "mm"))
    z = mom._zeros((3, 4), torch.device("cpu"))
    assert z.shape == (3, 4) and not z.any() and not list((tmp_path / "mm").iterdir())   # unlinked, still mapped
    mapped = context(src, tgt, docset(4, 2), tmp_path / "b").moments()
    for name, g in plain.groups.items():
        h = mapped.groups[name]
        assert torch.equal(g.G, h.G)
        for s in g.C:
            assert torch.equal(g.C[s], h.C[s])
