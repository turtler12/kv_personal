"""Token-identity features (``stage1.token_features = "embed_t_tm1"``, ``kvt.maps.tokfeat``) on a tiny Qwen3.5 hybrid
SOURCE (lily-merge 2026-10-23: the GQA-only refusal lifted for ``qwen3_5``; option A: the token block joins every
feature group, ``k``, ``v`` and the DeltaNet ``h``). The checks of tests/stage1/test_token_features.py
(tests/stage1/tokfeat_checks.py): the fit == the explicit float64 design ``[band | E[id_t], E[id_t-1]]`` (moments,
solve, held-out NRMSE), every application path supplies the same features, ``TrainableMap`` at init == the base map;
plus head sharding: ``tok`` / ``tokwin`` are replicated slots (``slot_plan`` None, ``gather_slots`` keeps them)."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import torch

from kvt.fit import check_token_source, token_feature_adapters
from kvt.maps import tokfeat
from kvt.stats.base import SHARED_LAYER
from tests.models_qwen35.q35_tiny import tiny_adapter
from tests.stage1 import tokfeat_checks as tc
from tests.stage1.stage1_helpers import docset


@pytest.fixture(autouse=True)
def _roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    yield


def _pair(root: Path):  # noqa: ANN202
    src = tiny_adapter(root, blocks=2, hidden=48, seed=1, name="tiny-q35-src")
    tgt = tiny_adapter(root, blocks=3, hidden=64, seed=2, name="tiny-q35-tgt")
    return src, tgt


def test_token_block_joins_every_group(tmp_path: Path) -> None:
    src, tgt = _pair(tmp_path)
    ctx = tc.tok_context(src, tgt, docset(4, 2, vocab=97), tmp_path)
    assert sorted(g.name for g in ctx.groups) == ["h+tok", "k+tok", "v+tok"]
    assert all(g.shared == ("tok",) and g.shared_widths == (2 * 48,) for g in ctx.groups)


def test_fit_equals_explicit_ridge_on_band_and_token_features(tmp_path: Path) -> None:
    src, tgt = _pair(tmp_path)
    docs = docset(6, 2, lengths=(96, 90, 100), vocab=97)
    m = tc.check_fit(src, tgt, docs, tmp_path, nu=1)
    assert {lm.target_slot for lm in m.layers} == {"k", "v", "q_pre", "k_pre", "v_pre", "a", "b"}
    # DeltaNet targets read the h band + tok; attention targets the k / v band + tok
    assert all(lm.inputs[0][1] == ("h" if lm.target_slot not in ("k", "v") else lm.target_slot) for lm in m.layers)


def test_application_paths_supply_the_same_features(tmp_path: Path) -> None:
    src, tgt = _pair(tmp_path)
    docs = docset(4, 2, vocab=97)
    _ctx, m, _rec = tc.fit(src, tgt, docs, tmp_path, nu=1)
    plain = tiny_adapter(tmp_path, blocks=2, hidden=48, seed=1, name="tiny-q35-src")
    tc.check_paths(src, tgt, docs, m, plain_src=plain,
                   trainable_slots=("k", "v", "q_pre", "k_pre", "v_pre", "a", "b"))


def test_token_slots_are_replicated_under_head_sharding(tmp_path: Path) -> None:
    from kvt.dist.shard_deltanet import REPLICATED_SLOTS, gather_slots, hybrid_plan, slot_plan

    src, _ = _pair(tmp_path)
    assert {"tok", "tokwin"} <= set(REPLICATED_SLOTS)
    plan = hybrid_plan(src.model, 0, 2)          # a fake 2-rank plan (rank 0): no process group needed below
    assert slot_plan(plan, "tok") is None and slot_plan(plan, "tokwin") is None and slot_plan(plan, "k") is not None
    t = torch.randn(1, 5, 96)
    per = [t, None]
    got = gather_slots({"tok": per}, plan)       # replicated: no collective, unchanged
    assert got["tok"][SHARED_LAYER] is t and got["tok"][1] is None


def test_fit_refuses_unknown_source_adapters() -> None:
    assert {"gqa", "qwen3_5", "mla_dsa", "gemma4_kv", "dsv4"} == set(token_feature_adapters())
    for ok in ("gqa", "qwen3_5", "mla_dsa", "gemma4_kv"):
        check_token_source(ok, "p:m")
    with pytest.raises(ValueError, match="gemma4"):
        check_token_source("gemma4", "p:m")      # the h-feature Gemma kind: not wired


def test_enable_reads_the_source_embedding_table(tmp_path: Path) -> None:
    src, _ = _pair(tmp_path)
    tokfeat.enable(src, "embed_t_tm1")
    assert tokfeat.table(src) is src.model.get_input_embeddings().weight
    assert tokfeat.token_bytes(src) == 2 * 48 * tokfeat.table(src).element_size()
