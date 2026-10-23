"""Token-identity features (``stage1.token_features = "embed_t_tm1"``, ``kvt.maps.tokfeat``) on a tiny Gemma-4 KV
SOURCE (``gemma4_kv``, 2026-10-24; D38): E_src = ``get_input_embeddings().weight`` (the RAW table: Gemma's
sqrt(hidden) scale is applied in its forward and is not part of the features; the per-layer input embeddings are not
used). The checks of tests/stage1/tokfeat_checks.py: the fit == the explicit float64 design ``[band | E[id_t],
E[id_t-1]]`` (the token block joins the one k_src+v_src group), every application path supplies the same features,
``TrainableMap`` at init == the base map; tok / tokwin are replicated (source) slots of the Gemma shard plan."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest

from kvt.maps import tokfeat
from tests.models_gemma4.test_gemma4 import tiny_adapter, tiny_kv_adapter
from tests.stage1 import tokfeat_checks as tc
from tests.stage1.stage1_helpers import docset


@pytest.fixture(autouse=True)
def _roots(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    yield


def _pair(root: Path):  # noqa: ANN202
    return tiny_kv_adapter(root / "kv"), tiny_adapter(root, "31b")


def test_raw_embedding_table(tmp_path: Path) -> None:
    src, _ = _pair(tmp_path)
    tokfeat.enable(src, "embed_t_tm1")
    emb = src.model.get_input_embeddings()
    assert tokfeat.table(src) is emb.weight
    assert float(emb.embed_scale) != 1.0      # Gemma scales in forward; the features use the unscaled rows
    assert tokfeat.token_bytes(src) == 2 * 64 * tokfeat.table(src).element_size()


def test_token_block_joins_the_group(tmp_path: Path) -> None:
    src, tgt = _pair(tmp_path)
    ctx = tc.tok_context(src, tgt, docset(4, 2, vocab=97), tmp_path)
    assert [g.name for g in ctx.groups] == ["k_src+v_src+tok"]
    assert all(g.shared == ("tok",) and g.shared_widths == (2 * 64,) for g in ctx.groups)


def test_fit_equals_explicit_ridge_on_band_and_token_features(tmp_path: Path) -> None:
    src, tgt = _pair(tmp_path)
    m = tc.check_fit(src, tgt, docset(6, 2, lengths=(40, 37, 44), vocab=97), tmp_path, nu=2)
    assert {lm.target_slot for lm in m.layers} == {"k_sw", "v_sw", "k_g"}


def test_application_paths_supply_the_same_features(tmp_path: Path) -> None:
    src, tgt = _pair(tmp_path)
    docs = docset(4, 2, lengths=(40, 37, 44), vocab=97)
    _ctx, m, _rec = tc.fit(src, tgt, docs, tmp_path, nu=2)
    tc.check_paths(src, tgt, docs, m, plain_src=tiny_kv_adapter(tmp_path / "kv"),
                   trainable_slots=("k_sw", "v_sw", "k_g"), prefix_tol=1e-5)   # the sliding tail: tiling noise


def test_token_slots_are_replicated_source_slots(tmp_path: Path) -> None:
    from kvt.models.gemma4 import gemma4_shard_plan

    _, tgt = _pair(tmp_path)
    plan = gemma4_shard_plan(tgt.model, 0, 2)
    assert plan.slot_plan("tok") is None and plan.slot_plan("tokwin") is None and plan.slot_plan("k_sw") is not None
