"""Shared fixtures of tests/stage1: toy pairs (FakeAdapter), doc sets, Stage1Context builders and a full-tensor
reference for the moments."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import torch

from kvt.config.schema import SpeedConfig
from kvt.data.base import Doc, DocSet
from kvt.methods.base import Stage1Context
from kvt.models.base import Slots, feature_groups, routing
from kvt.stats.base import FeatureGroup
from kvt.stats.capture import capture_moments, capture_set, doc_slots
from kvt.store.checkpoint import Checkpoint
from tests.fakes.fake_adapter import FakeAdapter, FakeConfig, FakeMlaAdapter

SPEED = SpeedConfig(moments_device="cpu", moments_checkpoint_docs=2)


def gqa_pair(dtype_bits: int = 32) -> tuple[FakeAdapter, FakeAdapter]:
    """Equal KV head counts (same-head R^2 scoring needs them), different depth."""
    src = FakeAdapter.build(FakeConfig(family="gqa", layers=2, hidden=24, heads=2, kv_heads=2, head_dim=8, seed=10,
                                       dtype_bits=dtype_bits), name="src-gqa")
    tgt = FakeAdapter.build(FakeConfig(family="gqa", layers=3, hidden=32, heads=4, kv_heads=2, head_dim=8, seed=11,
                                       dtype_bits=dtype_bits), name="tgt-gqa")
    return src, tgt


def mla_pair() -> tuple[FakeMlaAdapter, FakeMlaAdapter]:
    """GLM-like: source without index, receiver with an index slot on layers 0, 2."""
    src = FakeMlaAdapter.build(FakeConfig(family="mla_dsa", layers=3, hidden=24, heads=2, head_dim=6, latent=8,
                                          rope_k=4, index=0, seed=12), name="src-mla")
    tgt = FakeMlaAdapter.build(FakeConfig(family="mla_dsa", layers=4, hidden=32, heads=4, head_dim=8, latent=8,
                                          rope_k=4, index=6, index_every=2, seed=13), name="tgt-mla")
    return src, tgt


def docset(n_train: int, n_select: int, *, lengths: tuple[int, ...] = (40, 37, 44), seed: int = 0,
           vocab: int = 61) -> DocSet:
    g = torch.Generator().manual_seed(seed)

    def doc(i: int, tag: str) -> Doc:
        n = lengths[i % len(lengths)]
        return Doc(id=f"{tag}{i}", ids=tuple(int(v) for v in torch.randint(4, vocab, (n,), generator=g)),
                   family=None)

    return DocSet.of("pool:test", [doc(i, "t") for i in range(n_train)], [doc(i, "s") for i in range(n_select)])


def groups_of(src: FakeAdapter, tgt: FakeAdapter) -> tuple[dict[str, tuple[str, ...]], tuple[FeatureGroup, ...]]:
    route = routing(src.kind, tgt.kind, src.cache, tgt.cache)
    return route, feature_groups(route, src.cache)


def context(src: FakeAdapter, tgt: FakeAdapter, docs: DocSet, root: Path, *, stride: int = 2,
            target_cov: bool = False, rw: tuple[int, int, int] = (4, 8, 1),
            log: Callable[[str], None] = lambda s: None, job: str = "job") -> Stage1Context:
    """A Stage1Context over the toy pair: moments / captures computed lazily (cached), checkpoint under ``root``."""
    route, groups = groups_of(src, tgt)
    cache: dict[str, object] = {}

    def moments():  # noqa: ANN202
        if "m" not in cache:
            cache["m"] = capture_moments(src, tgt, docs, route, groups, stride=stride, target_cov=target_cov,
                                         ckpt=Checkpoint(f"{job}-moments", {"t": 1}, root=root / "mom"), speed=SPEED,
                                         log=log)
        return cache["m"]

    def captures():  # noqa: ANN202
        if "c" not in cache:
            q, gap, sinks = rw
            cache["c"] = capture_set(src, tgt, docs, stride=stride, query_every=q, min_gap=gap, sinks=sinks,
                                     speed=SPEED, log=log)
        return cache["c"]

    return Stage1Context(pair=None, map_name="test", method=None, src_spec=src.spec, tgt_spec=tgt.spec,  # type: ignore[arg-type]
                         src_cache=src.cache, tgt_cache=tgt.cache, routing=route, groups=groups, docs=lambda: docs,
                         moments=moments, captures=captures, models=lambda: (src, tgt),
                         ckpt=Checkpoint(job, {"t": 1}, root=root / "fit"), speed=SPEED, log=log)


def strided(adapter: FakeAdapter, docs: DocSet, stride: int, which: str = "train") -> list[Slots]:
    return [doc_slots(adapter, torch.tensor([list(d.ids)]), stride=stride) for d in getattr(docs, which)]


def design(slots: list[Slots], inputs: tuple[tuple[int, str], ...]) -> torch.Tensor:
    """[N, p] float64 of bf16-rounded features (the stage-1 rounding), docs concatenated."""
    rows = []
    for s in slots:
        rows.append(torch.cat([s[slot][layer][0].to(torch.bfloat16).double() for layer, slot in inputs], -1))
    return torch.cat(rows, 0)
