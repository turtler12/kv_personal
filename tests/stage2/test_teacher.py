"""TeacherCache tiers, held-out disk persistence, auto budgets."""

from __future__ import annotations

from pathlib import Path

import torch

from kvt.config.schema import SpeedConfig
from kvt.train.base import TeacherOut
from kvt.train.teacher import GiB, TeacherCache, memo_budgets, memo_for


def _out(n: int, seed: int) -> TeacherOut:
    return TeacherOut(logits=torch.randn(n, 11, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16),
                      topk_values=None, topk_indices=None, trace=None)


def test_tiers_and_disk(tmp_path: Path) -> None:
    one = _out(4, 0).logits.numel() * 2
    memo = TeacherCache(gpu_gb=one / GiB, host_gb=one / GiB, disk_dir=tmp_path / "t")   # "gpu" tier on cpu here
    memo.put("a", _out(4, 0), heldout=False)
    memo.put("b", _out(4, 1), heldout=True)
    memo.put("c", _out(4, 2), heldout=True)          # memory full: disk only
    assert memo.nbytes() == 2 * one
    assert torch.equal(memo.get("a").logits, _out(4, 0).logits)
    assert sorted(p.name for p in (tmp_path / "t").iterdir()) == ["b.safetensors", "c.safetensors"]
    got = memo.get("c")
    assert got is not None and got.logits.dtype == torch.bfloat16 and torch.equal(got.logits, _out(4, 2).logits)
    assert memo.disk_hits == 1 and memo.get("zz") is None and memo.misses == 1
    fresh = TeacherCache(gpu_gb=0, host_gb=0, disk_dir=tmp_path / "t")
    assert torch.equal(fresh.get("b").logits, _out(4, 1).logits) and fresh.get("a") is None


def test_topk_and_torn_file(tmp_path: Path) -> None:
    memo = TeacherCache(gpu_gb=0, host_gb=0, disk_dir=tmp_path)
    out = TeacherOut(logits=None, topk_values=torch.rand(3, 2), topk_indices=torch.randint(0, 9, (3, 2)), trace=None)
    memo.put("k", out, heldout=True)
    got = memo.get("k")
    assert got.logits is None and torch.equal(got.topk_indices, out.topk_indices)
    (tmp_path / "bad.safetensors").write_bytes(b"\x10\x00\x00")
    assert memo.get("bad") is None


def test_budgets() -> None:
    gpu, host = memo_budgets(SpeedConfig(), device="cpu", need_bytes=10 * GiB, free_host=8 * GiB)
    assert gpu == 0 and host == 2.0                       # auto: 25% of free host, capped at the need
    gpu, host = memo_budgets(SpeedConfig(teacher_memo_gpu_gb=1.5, teacher_memo_gb=3.0), device="cpu", need_bytes=1)
    assert (gpu, host) == (1.5, 3.0)
    memo = memo_for(SpeedConfig(heldout_teacher_disk=False), device="cpu", receiver="r", need_bytes=GiB,
                    free_host=GiB)
    assert memo.disk_dir is None
    assert memo_for(SpeedConfig(), device="cpu", receiver="r", need_bytes=1, free_host=GiB).disk_dir.name == "r"
