from types import SimpleNamespace

import torch

from kvt.dist.shard import ShardPlan
from kvt.stats import capture
from kvt.stats.gather import gather_heads


def _plan() -> ShardPlan:
    return ShardPlan(rank=0, world=2, n_q=4, n_kv=2, head_dim=2, q=slice(0, 2), kv=slice(0, 1))


def test_chunked_gather_heads_is_exact_and_bounds_rows(monkeypatch) -> None:
    from kvt.dist import tp

    calls: list[int] = []

    def all_gather(t: torch.Tensor, dim: int) -> torch.Tensor:
        calls.append(t.shape[-2])
        return torch.cat((t, t + 100), dim=dim)

    monkeypatch.setattr(tp, "backend", "gloo")
    monkeypatch.setattr(tp, "all_gather", all_gather)
    x = torch.arange(2 * 7 * 2, dtype=torch.float32).reshape(2, 7, 2)

    chunked = gather_heads(x, _plan(), -1, kv=True, chunk_rows=3)
    chunk_calls = list(calls)
    calls.clear()
    whole = gather_heads(x, _plan(), -1, kv=True)

    assert torch.equal(chunked, whole)
    assert chunk_calls == [3, 3, 1]
    assert calls == [7]


def test_doc_slots_plumbs_gather_chunk_rows(monkeypatch) -> None:
    seen: list[int | None] = []
    slots = {"k": [torch.ones(1, 5, 2)]}
    adapter = SimpleNamespace(
        input_device=torch.device("cpu"),
        capture_slots=lambda ids, *, stride, chunk: slots,
    )

    def gather(_adapter, got, *, chunk_rows=None):
        seen.append(chunk_rows)
        return got

    monkeypatch.setattr(capture, "gather_slots", gather)
    got = capture.doc_slots(adapter, torch.ones(1, 5, dtype=torch.long), stride=1, chunk=5,
                            gather_chunk_rows=2)

    assert got is slots
    assert seen == [2]
