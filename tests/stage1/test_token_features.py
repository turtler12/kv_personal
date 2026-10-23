"""Token-identity features (``ReldepthRidgeConfig.token_features``, ``kvt.maps.tokfeat``) on a toy GQA pair:

* the feature formula ``[E[id_t], E[id_{t-1}]]`` (zero previous token at position 0, packed resets) vs a direct loop;
* key neutrality: groups / configs without the knob serialise exactly as before;
* the fit with the knob == an explicit float64 design ``[band KV features | token features]`` (moments, solve, held-out
  NRMSE through the slot-cache pieces), the token columns computed here from the embedding table independently;
* every application path supplies the same features: ``bridge.source_slots`` / ``packed_source_slots`` /
  ``mapped_prefix``, ``MappedPrefix.pieces`` (token features across piece boundaries), ``Lookup.pieces`` in chunks,
  and the stage-2 ``TrainableMap`` at init == the base map.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
import torch
from stage1_helpers import SPEED, context, docset, gqa_pair, strided

from kvt.config.keys import plain
from kvt.config.schema import DocSetConfig, LowRankAdapter, ReldepthRidgeConfig
from kvt.maps import bridge, tokfeat
from kvt.maps.artifact import SlotMap
from kvt.methods.base import stage1_plugin
from kvt.methods.ridge import stage1_rules
from kvt.stats.base import SHARED_LAYER, FeatureGroup
from kvt.stats.capture import Lookup, capture_moments
from kvt.store.checkpoint import Checkpoint

DOCS = DocSetConfig(source="pool", name="test", families={}, n_train=4, n_select=2, context_len=44, stride=2,
                    scan_limit=10, token_cap=0)
KIND = "embed_t_tm1"
LONG = (96, 90, 100)


def tok_pair():  # noqa: ANN201
    src, tgt = gqa_pair()
    src.model.get_input_embeddings = lambda: src.model.embed     # the toy LM's table under the HF accessor
    return src, tgt


def tok_context(src, tgt, docs, root: Path):  # noqa: ANN001, ANN201
    ctx = context(src, tgt, docs, root)
    hidden = int(src.model.embed.weight.shape[1])
    groups = tokfeat.with_tokens(ctx.groups, KIND, hidden)
    tokfeat.enable(src, KIND)
    cache: dict[str, object] = {}   # the context's lazy moments, over the token groups

    def moments():  # noqa: ANN202
        if "m" not in cache:
            cache["m"] = capture_moments(src, tgt, docs, ctx.routing, groups, stride=DOCS.stride, target_cov=False,
                                         ckpt=Checkpoint("tok-moments", {"t": 1}, root=root / "mom-tok"), speed=SPEED,
                                         log=lambda s: None)
        return cache["m"]

    ctx.groups, ctx.moments = groups, moments
    return ctx


def ref_tokens(emb: torch.Tensor, ids: list[int], cols: range, positions: list[int] | None = None) -> torch.Tensor:
    """[len(cols), 2d] by a direct loop over the columns."""
    rows = []
    for c in cols:
        pos = c if positions is None else positions[c]
        prev = emb[ids[c - 1]] if pos > 0 else torch.zeros_like(emb[0])
        rows.append(torch.cat([emb[ids[c]], prev]))
    return torch.stack(rows)


def test_feature_formula_and_resets() -> None:
    g = torch.Generator().manual_seed(0)
    emb = torch.randn(50, 6, generator=g)
    ids = [int(v) for v in torch.randint(0, 50, (13,), generator=g)]
    t = torch.tensor([ids])
    for start, stride in ((0, 1), (0, 3), (4, 2)):
        cols = range(start, 13, stride)
        got = tokfeat.features(emb, t, torch.tensor(list(cols)))[0]
        assert torch.equal(got, ref_tokens(emb, ids, cols))
    pos = [0, 1, 2, 3, 0, 1, 2, 0, 1, 2, 3, 4, 5]          # three packed sequences
    got = tokfeat.features(emb, t, torch.arange(13), torch.tensor([pos]))[0]
    assert torch.equal(got, ref_tokens(emb, ids, range(13), pos))
    assert torch.equal(got[4, 6:], torch.zeros(6)) and torch.equal(got[7, 6:], torch.zeros(6))


def test_keys_without_the_knob_are_unchanged() -> None:
    g = FeatureGroup(name="k", slots=("k",), layers=(0, 1), widths=(16,))
    assert plain(g) == {"name": "k", "slots": ["k"], "layers": [0, 1], "widths": [16]}
    cfg = ReldepthRidgeConfig(docs=DOCS, nu=2, lam=0.01, center=False, intercept={"*": "none"})
    assert "token_features" not in plain(cfg)
    on = ReldepthRidgeConfig(docs=DOCS, nu=2, lam=0.01, center=False, intercept={"*": "none"}, token_features=KIND)
    assert plain(on)["token_features"] == KIND
    (gt,) = tokfeat.with_tokens((g,), KIND, 5)
    assert plain(gt)["shared"] == ["tok"] and plain(gt)["shared_widths"] == [10] and gt.n_features == 42
    assert gt.offset("tok", SHARED_LAYER) == 32 and gt.index(((1, "k"), (0, "tok"))).tolist() == [
        *range(16, 32), *range(32, 42)]


def _design(src, docs, which: str, stride: int, inputs) -> torch.Tensor:  # noqa: ANN001
    """[N, p] float64 of bf16-rounded features: band KV blocks from the source's slots, the token block from the
    embedding table (independent of kvt.maps.tokfeat)."""
    emb = src.model.embed.weight.detach()
    rows = []
    for d, s in zip(getattr(docs, which), strided(src, docs, stride, which), strict=True):
        parts = []
        for layer, slot in inputs:
            if slot == "tok":
                parts.append(ref_tokens(emb, list(d.ids), range(0, len(d.ids), stride)))
            else:
                parts.append(s[slot][layer][0])
        rows.append(torch.cat([p.to(torch.bfloat16).double() for p in parts], -1))
    return torch.cat(rows, 0)


def test_fit_equals_explicit_ridge_on_band_and_token_features(tmp_path: Path) -> None:
    src, tgt = tok_pair()
    docs = docset(6, 2, lengths=LONG)      # 6 x ~48 rows at stride 2 for 80 features: a well-posed toy design
    ctx = tok_context(src, tgt, docs, tmp_path)
    cfg = ReldepthRidgeConfig(docs=DOCS, nu=2, lam=0.01, center=False, intercept={"*": "none"}, token_features=KIND)
    m, rec = stage1_plugin("reldepth_ridge")().fit(cfg, ctx)
    assert rec["token_features"] == KIND
    t_train = strided(tgt, docs, DOCS.stride, "train")
    worst_g = worst_p = 0.0
    for lm in m.layers:
        assert lm.inputs[-1] == (SHARED_LAYER, "tok") and lm.d_in == 2 * 16 + 2 * 24
        assert [slot for _, slot in lm.inputs[:-1]] == [lm.target_slot] * 2
        x = _design(src, docs, "train", DOCS.stride, lm.inputs)
        y = torch.cat([t[lm.target_slot][lm.target_layer][0].to(torch.bfloat16).double() for t in t_train])
        gm = ctx.moments().group_of(lm.target_slot)
        idx = gm.group.index(lm.inputs)
        pos = tgt.cache.slot(lm.target_slot).layers.index(lm.target_layer)
        G, C = gm.G[idx[:, None], idx[None, :]], gm.C[lm.target_slot][idx][:, pos * lm.d_out:(pos + 1) * lm.d_out]
        xx, xy = x.T @ x, x.T @ y
        worst_g = max(worst_g, float((G - xx).abs().max() / xx.abs().max()),
                      float((C - xy).abs().max() / xy.abs().max()))
        exact = torch.linalg.solve(xx + 0.01 * torch.eye(x.shape[1], dtype=torch.float64), xy)   # float64 ridge
        pred, ref = x @ lm.W.double(), x @ exact
        worst_p = max(worst_p, float((pred - ref).norm() / ref.norm()))
    print(f"\ntoken-feature fit vs the explicit float64 design: moments (G, C) max rel {worst_g:.2e}; predictions "
          f"x W rel {worst_p:.2e} vs the float64 ridge (the fit solves in {stage1_rules().fit.solve_dtype})")
    assert worst_g < 1e-6 and worst_p < 1e-3
    # held-out NRMSE: the pass's select-doc pieces carry the same token features
    stride = stage1_rules().docs.select_stride
    num: dict[str, float] = {}
    den: dict[str, float] = {}
    t_sel = strided(tgt, docs, stride, "select")
    for lm in m.layers:
        x = _design(src, docs, "select", stride, lm.inputs)
        y = torch.cat([t[lm.target_slot][lm.target_layer][0].to(torch.bfloat16).double() for t in t_sel])
        e = float(((x.float() @ lm.W).double() - y).pow(2).sum())
        num[lm.target_slot] = num.get(lm.target_slot, 0.0) + e
        den[lm.target_slot] = den.get(lm.target_slot, 0.0) + float((y * y).sum())
    for s in num:
        assert rec["nrmse"][s] == pytest.approx(math.sqrt(num[s] / den[s]), rel=1e-5)
    # the knob only adds: the token-free map of the same docs is a different (worse in-sample) fit
    off, rec_off = stage1_plugin("reldepth_ridge")().fit(
        ReldepthRidgeConfig(docs=DOCS, nu=2, lam=0.01, center=False, intercept={"*": "none"}),
        context(src, tgt, docs, tmp_path / "off"))
    assert all(lm.inputs[-1][1] != "tok" for lm in off.layers)
    assert rec["nrmse_train"]["pooled"] <= rec_off["nrmse_train"]["pooled"] + 1e-9


def test_knob_and_groups_must_agree(tmp_path: Path) -> None:
    src, tgt = tok_pair()
    docs = docset(4, 2)
    cfg = ReldepthRidgeConfig(docs=DOCS, nu=2, lam=0.01, center=False, intercept={"*": "none"}, token_features=KIND)
    with pytest.raises(ValueError, match="shared blocks"):
        stage1_plugin("reldepth_ridge")().fit(cfg, context(src, tgt, docs, tmp_path))


def _tok_map(tmp_path: Path):  # noqa: ANN202
    src, tgt = tok_pair()
    docs = docset(4, 2)
    ctx = tok_context(src, tgt, docs, tmp_path)
    cfg = ReldepthRidgeConfig(docs=DOCS, nu=2, lam=0.01, center=False, intercept={"*": "none"}, token_features=KIND)
    m, _ = stage1_plugin("reldepth_ridge")().fit(cfg, ctx)
    return src, tgt, docs, m


def test_application_paths_supply_the_same_features(tmp_path: Path) -> None:
    src, tgt, docs, m = _tok_map(tmp_path)
    assert tokfeat.map_kind(m) == KIND
    emb = src.model.embed.weight.detach()
    ids = list(docs.select[0].ids)
    t = torch.tensor([ids])
    want = ref_tokens(emb, ids, range(len(ids)))
    # whole prefill
    sl = bridge.source_slots(src, t)
    assert torch.equal(sl["tok"][SHARED_LAYER][0], want)
    # a source without the switch carries none, and a map reading them refuses it
    plain_src, _ = gqa_pair()
    assert "tok" not in bridge.source_slots(plain_src, t)
    with pytest.raises(KeyError, match="tok"):
        bridge.mapped_prefix(plain_src, tgt, m, t, map_dtype=torch.float32)
    # the eval prefix: mapped_prefix == the map applied to [KV | explicit token features]
    cache = bridge.mapped_prefix(src, tgt, m, t, map_dtype=torch.float32)
    got = tgt.to_slots(cache)
    manual = m.apply({**src.to_slots(src.prefill(t).cache), "tok": [want[None], None]}, dtype=torch.float32)
    ref_cache = tgt.from_slots(manual, positions=torch.arange(len(ids)), dtype=tgt.dtype, frozen=False)
    ref = tgt.to_slots(ref_cache)
    for s in ("k", "v"):
        for a, b in zip(got[s], ref[s], strict=True):
            assert torch.equal(a, b)
    # piecewise eval prefix (paged decode): token features across piece boundaries
    from kvt.evals.arms import MappedPrefix

    mp = MappedPrefix(key="d", ids=tuple(ids), source=src, slot_map=m, map_dtype="fp32")
    orig = src.capture_chunks
    src.capture_chunks = lambda i, stride, chunk: orig(i, stride=stride, chunk=7)   # type: ignore[method-assign]
    pieces = list(mp.pieces(tgt, chunk=5))
    src.capture_chunks = orig  # type: ignore[method-assign]
    assert len(pieces) > 2
    whole = tgt.to_slots(mp.build(tgt))
    for s in ("k", "v"):
        for layer in range(3):
            cat = torch.cat([tgt.to_slots(p)[s][layer] for p in pieces], dim=1)
            scale = float(whole[s][layer].abs().max())   # a chunked source prefill: float noise only
            assert float((cat - whole[s][layer]).abs().max()) <= 1e-5 * scale
    # the stage-1 lookup in chunks (the held-out pass): every piece's token rows
    lk = Lookup(src, 2)
    rows = torch.cat([p["tok"][SHARED_LAYER][0] for p in lk.pieces(ids, 8)])
    assert torch.equal(rows, ref_tokens(emb, ids, range(0, len(ids), 2)))
    # stage 2: the trainable map at init (B = 0) is the base map on the same source slots; trained, it folds back
    from kvt.maps.trainable import TrainableMap

    tm = TrainableMap(m, LowRankAdapter(rank=4, init_std=0.02, alpha=None, train_means=False), ("k", "v"))

    def close(a, b) -> None:  # noqa: ANN001 - the trainable product is a split bf16 GEMM (~1e-5)
        for s in ("k", "v"):
            for x, y in zip(a[s], b[s], strict=True):
                x, y = x.detach(), y.detach()
                assert float((x - y).abs().max()) <= 1e-4 * float(y.abs().max())

    close(tm(sl), m.apply(sl, dtype=torch.float32))
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for p in tm.parameters():
            p.add_(torch.randn(p.shape, generator=g) * 0.1)
    close(tm.fold().apply(sl, dtype=torch.float32), tm(sl))
    assert tokfeat.map_kind(tm.fold()) == KIND


def test_packed_sources_reset_the_previous_token(tmp_path: Path) -> None:
    src, _tgt = tok_pair()
    tokfeat.enable(src, KIND)
    emb = src.model.embed.weight.detach()
    a, b = [5, 9, 11, 7], [3, 3, 8]
    slots = {"k": [torch.zeros(1, 7, 2)] * 2}
    pos = torch.tensor([[0, 1, 2, 3, 0, 1, 2]])
    got = tokfeat.attach(slots, src, torch.tensor([a + b]), positions=pos)["tok"][SHARED_LAYER][0]
    want = torch.cat([ref_tokens(emb, a, range(4)), ref_tokens(emb, b, range(3))])
    assert torch.equal(got, want)


def test_map_round_trips_with_token_inputs(tmp_path: Path) -> None:
    _src, _tgt, _docs, m = _tok_map(tmp_path)
    m.save(tmp_path / "m.safetensors")
    back = SlotMap.load(tmp_path / "m.safetensors")
    assert back.digest() == m.digest() and tokfeat.map_kind(back) == KIND
