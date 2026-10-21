"""TeacherCache: memory tier, disk persistence of every put, auto budget."""

from __future__ import annotations

from pathlib import Path

import torch

from kvt.config.schema import SpeedConfig
from kvt.train.batching import room_bytes
from kvt.train.teacher import FORMAT, GiB, TeacherCache, memo_for
from kvt.store import atomic


def _hidden(n: int, seed: int) -> torch.Tensor:
    return torch.randn(n, 11, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)


def test_memory_tier_and_disk(tmp_path: Path) -> None:
    one = _hidden(4, 0).numel() * 2
    memo = TeacherCache(gpu_gb=0, host_gb=2 * one / GiB, disk_dir=tmp_path / "t")      # CPU: the host_gb budget
    for i, k in enumerate("abc"):
        memo.put(k, _hidden(4, i))                       # c: memory full, disk only
    memo.flush()
    assert memo.nbytes() == 2 * one and set(memo._mem) == {"a", "b"}
    assert torch.equal(memo.get("a"), _hidden(4, 0))
    assert sorted(p.name for p in (tmp_path / "t").iterdir()) == ["a.safetensors", "b.safetensors", "c.safetensors"]
    got = memo.get("c")
    assert got.dtype == torch.bfloat16 and torch.equal(got, _hidden(4, 2))
    assert memo.disk_hits == 1 and memo.get("zz") is None and memo.misses == 1
    fresh = TeacherCache(gpu_gb=0, host_gb=0, disk_dir=tmp_path / "t")
    assert torch.equal(fresh.get("b"), _hidden(4, 1)) and fresh.nbytes() == 0


def test_torn_or_foreign_file_is_a_miss(tmp_path: Path) -> None:
    memo = TeacherCache(gpu_gb=0, host_gb=0, disk_dir=tmp_path)
    (tmp_path / "bad.safetensors").write_bytes(b"\x10\x00\x00")
    atomic.save_safetensors_atomic(tmp_path / "old.safetensors", {"logits": _hidden(2, 0)}, {"format": "x"})
    assert memo.get("bad") is None and memo.get("old") is None and memo.misses == 2
    memo.put("k", _hidden(3, 1))
    memo.flush()
    assert atomic.load_safetensors(tmp_path / "k.safetensors")[1]["format"] == FORMAT


def test_budgets() -> None:
    memo = memo_for(SpeedConfig(), device="cpu", receiver="r", need_bytes=10 * GiB, free=8 * GiB)
    assert abs(memo.budget - room_bytes("cpu", 8 * GiB)) <= 1 and memo.disk_dir.name == "r"   # need > room
    assert memo_for(SpeedConfig(), device="cpu", receiver="r", need_bytes=100, free=8 * GiB).budget == 100
    assert memo_for(SpeedConfig(teacher_memo_gb=3.0), device="cpu", receiver="r", need_bytes=1).budget == 3 * GiB
    assert memo_for(SpeedConfig(heldout_teacher_disk=False), device="cpu", receiver="r", need_bytes=1,
                    free=GiB).disk_dir is None
