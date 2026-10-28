"""Training fast paths on the tiny DeepSeek-V4 Flash -> Pro pair (CPU): mapping only the block columns the receiver
reads builds the same cache and the same stage-2 loss / gradients; the stage-1 held-out pass reads stored receiver
targets with the live numbers; the slot store keeps block rows once per block; masked compressor states (no state slot
mapped, HF tails that never weigh in, vLLM fill of masked rows)."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from kvt import paths
from kvt.config.keys import plain
from kvt.config.load import load_pair
from kvt.fit import source_item, state_cache
from kvt.maps import bridge, tokfeat
from kvt.maps.stored import decode, encode, receiver_rows
from kvt.maps.trainable import TrainableMap
from kvt.config.schema import LowRankAdapter
from kvt.methods.base import Stage1Context
from kvt.methods.nrmse import heldout_pass
from kvt.models.base import feature_groups, routing
from kvt.models.dsv4 import MASKED_GATE, STATE_SLOTS, Dsv4Adapter
from kvt.stats import capture
from kvt.stats.capture import heldout_store, store_heldout
from kvt.store.checkpoint import Checkpoint
from kvt.train.batching import recompute_layers
from kvt_vllm import arch
from kvt_vllm import dsv4 as D
from tests.models_dsv4.test_dsv4 import _hf_state, _stage1, flash, fx, pro  # noqa: F401 - fixtures
from tests.models_dsv4.test_dsv4_vllm import Paged, _layout
from tests.stage1 import tokfeat_checks as tc
from tests.stage1.stage1_helpers import SPEED, docset


def _ids(n: int, seed: int = 4) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.tensor([[0, *torch.randint(4, 90, (n - 1,), generator=g).tolist()]])


def _same(a, b, ulps: int = 0) -> None:  # noqa: ANN001
    """Two HF V4 caches hold the same tensors: bit for bit, or within ``ulps`` bf16 roundings of the largest entry
    (a GEMM over fewer rows may round the fp32 map output differently)."""
    for i, (x, y) in enumerate(zip(_hf_state(a), _hf_state(b), strict=True)):
        assert x.keys() == y.keys(), i
        for k, u in x.items():
            v = y[k]
            if not torch.is_tensor(u):
                assert u == v, (i, k)
            elif ulps == 0:
                assert torch.equal(u, v), (i, k)
            else:
                assert u.shape == v.shape and u.dtype == v.dtype, (i, k)
                if u.numel():
                    tol = ulps * 2.0 ** -8 * float(u.float().abs().max())
                    assert float((u.float() - v.float()).abs().max()) <= tol, (i, k)


# ------------------------------------------------------------------------------------------------- first columns
@pytest.mark.parametrize("n, head, chunk", [(5, 0, None), (30, 0, None), (41, 3, None), (41, 6, 8), (29, 6, None)])
def test_block_columns_only_build_the_same_cache(flash, pro, tmp_path: Path, monkeypatch, n, head, chunk) -> None:  # noqa: ANN001, F811
    """Mapping each block's first column (its last too in a native-head block) = mapping every column: the same HF
    cache bit for bit, with and without a chat head and source ranges."""
    base, _ = _stage1(flash, pro, tmp_path)
    ids = _ids(n)
    hd = tuple(ids[0, :head].tolist()) or None
    calls: list[int] = []
    real = bridge.map_chunked

    def counted(slots, *a, **k):  # noqa: ANN001, ANN002, ANN003, ANN202
        calls.append(int(next(x for per in slots.values() for x in per if x is not None).shape[1]))
        return real(slots, *a, **k)

    monkeypatch.setattr(bridge, "map_chunked", counted)

    def build():  # noqa: ANN202
        with torch.inference_mode():
            return bridge.mapped_prefix(flash, pro, base, ids, map_dtype=torch.float32, head=hd, source_chunk=chunk)

    fast, rows = build(), sum(calls)
    calls.clear()
    monkeypatch.setattr(Dsv4Adapter, "block_rates", None)
    slow = build()
    _same(fast, slow, ulps=1)
    assert n < 8 or rows < sum(calls)             # fewer rows mapped
    monkeypatch.undo()
    kw = dict(map_dtype=torch.float32, chunk=None, cast={}, start=0, total=n, head=head)
    with torch.inference_mode():                   # the fp32 map output at the columns read: fp32 GEMM rounding
        src = bridge.source_slots(flash, ids)
        a = bridge._kept_mapped(src, base, pro, **kw)
        b = bridge.map_chunked(src, base, map_dtype=torch.float32, chunk=None)
    for s, r in pro.block_rates().items():
        cols = torch.arange(0, (n // r) * r, r)
        for x, y in zip(a[s], b[s], strict=True):
            if x is not None and len(cols):
                err = float((x[:, cols] - y[:, cols]).abs().max())
                assert err <= 5e-5 * float(y[:, cols].abs().max()), (s, err)


def test_block_columns_whose_first_maps_to_zero(flash, pro) -> None:  # noqa: ANN001, F811
    """A block whose mapped first column is the all-zero row reads its last column, as with every column mapped."""
    n = 37

    def zeroing(slots):  # noqa: ANN001, ANN202
        sw = next(x for x in slots["swa"] if x is not None)
        keep = (sw[..., :1] > 0).float()
        out = {}
        for s in pro.cache.slots:
            x = slots[s.name][flash.cache.slot(s.name).layers[0]].float() * keep
            out[s.name] = [x if t in s.layers else None for t in range(pro.cache.n_layers)]
        return out

    for seed in range(64):                         # a prefix where some block's first maps to zero, its last not
        ids = _ids(n, seed=seed)
        with torch.inference_mode():
            sw = next(x for x in bridge.source_slots(flash, ids)["swa"] if x is not None)[0, :, 0]
        if bool(((sw[0:n - n % 4:4] <= 0) & (sw[3:n - n % 4:4] > 0)).any()):
            break
    else:
        raise AssertionError("no such prefix")
    with torch.inference_mode():
        fast = bridge.mapped_prefix(flash, pro, zeroing, ids, map_dtype=None)
        pro.block_rates = None                     # type: ignore[assignment]
        slow = bridge.mapped_prefix(flash, pro, zeroing, ids, map_dtype=None)
    _same(fast, slow, ulps=1)


def test_block_columns_only_same_stage2_loss_and_grads(flash, pro, tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001, F811
    base, _ = _stage1(flash, pro, tmp_path)
    trainable = [s.name for s in pro.cache.mapped_slots if s.trainable]
    ctx_ids, cont = _ids(36, seed=5), torch.tensor([[60, 61, 62, 63, 64]])
    n, k = ctx_ids.shape[1], cont.shape[1]
    with torch.no_grad():
        teacher = pro.prefill(torch.cat([ctx_ids, cont], dim=1), logits_to_keep=k).logits.float().log_softmax(-1)
        src = bridge.source_slots(flash, ctx_ids)
    heads = [bridge.HeadRows(slots=bridge.native_head_slots(pro, ctx_ids[0, :3].tolist()), length=3)]

    def step():  # noqa: ANN202
        torch.manual_seed(0)
        tm = TrainableMap(base, LowRankAdapter(rank=4, init_std=0.05, alpha=None, train_means=False), trainable)
        cache = bridge.mapped_cache(src, tm, pro, positions=torch.arange(n), map_dtype=None, frozen=True, head=heads)
        with recompute_layers(pro.decoder_layers(), enabled=True):
            student = pro.forward(cont, cache, position_ids=torch.arange(n, n + k)[None],
                                  logits_to_keep=k).logits.float().log_softmax(-1)
        loss = (teacher.exp() * (teacher - student)).sum(-1).mean()
        loss.backward()
        return loss.detach(), {name: p.grad.clone() for name, p in tm.named_parameters()}

    l0, g0 = step()
    monkeypatch.setattr(Dsv4Adapter, "block_rates", None)
    l1, g1 = step()
    assert torch.allclose(l0, l1, rtol=1e-6, atol=0), (l0, l1)
    assert g0.keys() == g1.keys() and g0
    for name in g0:
        tol = 1e-5 * float(g1[name].abs().max()) + 1e-12
        assert float((g0[name] - g1[name]).abs().max()) <= tol, name


# ------------------------------------------------------------------------------------------------- held-out targets
def _heldout_ctx(src, tgt, root: Path, docs, route):  # noqa: ANN001, ANN202
    return Stage1Context(pair=None, map_name="t", method=None, src_spec=src.spec,  # type: ignore[arg-type]
                         tgt_spec=tgt.spec, src_cache=src.cache, tgt_cache=tgt.cache, routing=route, groups=(),
                         docs=lambda: docs, moments=None, models=lambda: (src, tgt),  # type: ignore[arg-type]
                         ckpt=Checkpoint("held", {"t": 1}, root=root), speed=SPEED, log=lambda s: None)


def test_heldout_pass_reads_stored_receiver_targets(flash, pro, tmp_path: Path, monkeypatch) -> None:  # noqa: ANN001, F811
    """Stored held-out targets (the two-phase stats step) give the live pass's sums exactly, without a receiver
    prefill; a doc the store lacks is prefilled live."""
    base, _ = _stage1(flash, pro, tmp_path)
    route = routing(flash.kind, pro.kind, flash.cache, pro.cache)
    docs = docset(2, 3, lengths=(40, 37, 44), vocab=97)
    live = heldout_pass({"m": base}, _heldout_ctx(flash, pro, tmp_path / "a", docs, route), tag="t", nll=False)
    store = heldout_store(paths.scratch_dir(SPEED.scratch_dir), pro.spec, route, stride=1)
    store_heldout(pro, docs.select[:2], store, set(route), stride=1, log=lambda s: None)
    assert all(set(store.get(k)) == set(route) for k in [p.stem for p in store.dir.glob("select-*.safetensors")])
    prefills: list[int] = []
    real = capture.Lookup.pieces

    def counted(self, ids, chunk=None):  # noqa: ANN001, ANN202
        if self.adapter is pro:
            prefills.append(len(ids))
        return real(self, ids, chunk)

    monkeypatch.setattr(capture.Lookup, "pieces", counted)
    got = heldout_pass({"m": base}, _heldout_ctx(flash, pro, tmp_path / "b", docs, route), tag="t", nll=False)
    assert prefills == [len(docs.select[2].ids)]        # only the doc the store lacks
    assert got["m"].sums == live["m"].sums and got["m"].sums


# ------------------------------------------------------------------------------------------------- slot store
def test_store_keeps_block_rows_once_per_block(flash, pro) -> None:  # noqa: ANN001, F811
    """A stage-2 prefix item stores each closed block's row once (runs) and the tails the receiver reads; it decodes
    to the source's slots bit for bit where the receiver reads them."""
    n = 300
    ids = [0, *torch.randint(4, 90, (n - 1,), generator=torch.Generator().manual_seed(0)).tolist()]
    got = source_item(flash, ids, None)
    keep = receiver_rows(routing(flash.kind, pro.kind, flash.cache, pro.cache), pro.slot_rows, n)
    tensors, layout = encode(got, keep)
    back = decode(tensors, layout, "cpu")
    for s, per in got.items():
        for i, x in enumerate(per):
            if x is None:
                continue
            k = keep.get(s, n)
            assert torch.equal(back[s][i][:, n - k:], x[:, n - k:]), (s, i)
            if s in flash.block_rates():
                r = flash.block_rates()[s]
                assert tensors[f"{s}.{i}"].shape[1] <= n // r + 1, (s, i)     # closed blocks + one zero run
            elif k < n:
                assert tensors[f"{s}.{i}"].shape[1] == k, (s, i)
    per_token = sum(x.numel() * x.element_size() for per in got.values() for x in per if x is not None)
    stored = sum(t.numel() * t.element_size() for t in tensors.values())
    assert stored < per_token / 4


# ------------------------------------------------------------------------------------------------- masked states
def test_masked_recipe_and_route() -> None:
    p = load_pair("deepseek-v4-flash__deepseek-v4-pro", maps=["sup1k_tad_tok", "sup1k_tad_tok_masked"])
    on, off = p.maps["sup1k_tad_tok_masked"].method, p.maps["sup1k_tad_tok"].method
    assert on.stage1.states == "masked" and off.stage1.states == "mapped"
    assert "states" not in plain(off.stage1)       # key-neutral at its default: existing keys unchanged
    import json

    from transformers import DeepseekV4Config

    from kvt.config.load import load_model
    from kvt.models.dsv4 import cache_spec
    from tests.models_dsv4.test_dsv4 import DATA

    src, tgt = (cache_spec(load_model(n), DeepseekV4Config.from_dict(json.loads((DATA / f"{n}.config.json")
                                                                                 .read_text())))
                for n in ("deepseek-v4-flash", "deepseek-v4-pro"))
    route = routing(Dsv4Adapter, Dsv4Adapter, src, tgt)
    same, scheme = state_cache(off, Dsv4Adapter, tgt, "t")
    assert same is tgt and scheme == Dsv4Adapter.SLOT_SCHEME
    masked, scheme = state_cache(on, Dsv4Adapter, tgt, "t")
    assert scheme == Dsv4Adapter.MASKED_SCHEME != Dsv4Adapter.SLOT_SCHEME
    assert {s.name for s in masked.mapped_slots} == {s.name for s in tgt.mapped_slots} - set(STATE_SLOTS)
    assert masked.slot_names == tgt.slot_names
    got = routing(Dsv4Adapter, Dsv4Adapter, src, masked)
    assert got == {t: r for t, r in route.items() if t not in STATE_SLOTS}
    assert not {g.name for g in feature_groups(got, src)} & set(STATE_SLOTS)
    from kvt.models.gqa import GqaAdapter

    with pytest.raises(ValueError, match="compressor-state"):
        state_cache(on, GqaAdapter, tgt, "t")


def _masked_stage1(src: Dsv4Adapter, tgt: Dsv4Adapter, root: Path):  # noqa: ANN202
    """``_stage1`` with ``stage1.states = "masked"`` (the receiver cache spec of ``kvt.fit.state_cache``)."""
    from types import SimpleNamespace

    from kvt.config.schema import ReldepthRidgeConfig
    from kvt.methods.base import stage1_plugin
    from kvt.models.base import feature_groups
    from kvt.stats.capture import capture_moments

    cache, _ = state_cache(SimpleNamespace(stage1=SimpleNamespace(states="masked")), Dsv4Adapter, tgt.cache, "t")
    route = routing(src.kind, tgt.kind, src.cache, cache)
    groups = tokfeat.with_tokens(feature_groups(route, src.cache), tc.KIND, int(tc.emb_of(src).shape[1]))
    tokfeat.enable(src, tc.KIND)
    docs = docset(4, 2, lengths=(40, 37, 44), vocab=97)
    box: dict[str, object] = {}

    def moments():  # noqa: ANN202
        if "m" not in box:
            box["m"] = capture_moments(src, tgt, docs, route, groups, stride=2, target_cov=False,
                                       ckpt=Checkpoint("dsv4m", {"t": 1}, root=root / "mom"), speed=SPEED,
                                       log=lambda s: None)
        return box["m"]

    ctx = Stage1Context(pair=None, map_name="test", method=None, src_spec=src.spec,  # type: ignore[arg-type]
                        tgt_spec=tgt.spec, src_cache=src.cache, tgt_cache=cache, routing=route, groups=groups,
                        docs=lambda: docs, moments=moments, models=lambda: (src, tgt),
                        ckpt=Checkpoint("jobm", {"t": 1}, root=root / "fit"), speed=SPEED, log=lambda s: None)
    cfg = ReldepthRidgeConfig(nu=2, token_features=tc.KIND, docs=tc.DOCS, lam=0.01, center=False,
                              intercept={"*": "none"}, band="type_abs_depth", states="masked")
    return stage1_plugin("reldepth_ridge")().fit(cfg, ctx), groups


def test_masked_states_map_and_hf_cache(flash, pro, tmp_path: Path) -> None:  # noqa: ANN001, F811
    """A masked-state map has no state slot; its HF cache holds masked tails (kv 0, gate -1e30) whose values never
    reach the logits, also when the next blocks close over them."""
    (m, _), groups = _masked_stage1(flash, pro, tmp_path)
    assert not set(m.target_slots()) & set(STATE_SLOTS)
    assert not {s for lm in m.layers for _, s in lm.inputs} & set(STATE_SLOTS)
    assert not {s for g in groups for s in g.slots} & set(STATE_SLOTS)        # no state moments either
    n, k = 30, 9                                   # open CSA (2 rows + overlap) and HCA (6 rows) tails; both close
    ids = torch.cat([_ids(n, seed=2), torch.tensor([[60, 61, 62, 63, 64, 65, 66, 67, 68]])], dim=1)
    with torch.inference_mode():
        cache = bridge.mapped_prefix(flash, pro, m, ids[:, :n], map_dtype=torch.float32)
        noisy = bridge.mapped_prefix(flash, pro, m, ids[:, :n], map_dtype=torch.float32)
    seen = 0
    g = torch.Generator().manual_seed(1)
    for layer in noisy.layers:
        for attr in ("buffer_kv", "overlap_kv"):
            for name, v in getattr(layer, attr, {}).items():
                if v is None or not v.numel():
                    continue
                gate = getattr(layer, attr.replace("kv", "gate"))[name]
                assert not v.any() and bool((gate == MASKED_GATE).all()), (attr, name)
                getattr(layer, attr)[name] = torch.randn(v.shape, generator=g).to(v.dtype)
                seen += 1
    assert seen
    pos = torch.arange(n, n + k)[None]
    with torch.inference_mode():
        a = pro.forward(ids[:, n:], cache, position_ids=pos, logits_to_keep=k).logits
        b = pro.forward(ids[:, n:], noisy, position_ids=pos, logits_to_keep=k).logits
    assert torch.equal(a, b)
    with torch.inference_mode():
        rows = pro.cache_rows(bridge.mapped_prefix(flash, pro, m, ids[:, :n], map_dtype=torch.float32), n)
    assert not set(rows) & set(STATE_SLOTS)
    trainable = [s.name for s in pro.cache.slots if s.trainable and s.name in m.target_slots()]
    tm = TrainableMap(m, LowRankAdapter(rank=4, init_std=0.05, alpha=None, train_means=False), trainable)
    with torch.no_grad():
        src = bridge.source_slots(flash, ids[:, :n])
    grad = bridge.mapped_cache(src, tm, pro, positions=torch.arange(n), map_dtype=None, frozen=True)
    out = pro.forward(ids[:, n:], grad, position_ids=pos, logits_to_keep=k).logits.float()
    out.square().mean().backward()                 # stage 2 on a masked-state map: the adapter trains, finite
    gs = [p.grad for p in tm.parameters()]
    assert gs and all(g is not None and torch.isfinite(g).all() for g in gs) and any(g.abs().sum() > 0 for g in gs)


@pytest.mark.parametrize("dtype", ["bfloat16", "fp8_ds_mla"])
def test_masked_states_vllm_file_and_fill(flash, pro, tmp_path: Path, dtype: str) -> None:  # noqa: ANN001, F811
    """A masked-state file has no state rows (``file_bytes`` without states); the fill writes kv 0 and gate -1e30 at
    the state tails (no ``ape``) and every other row as the full file does."""
    (m, _), _ = _masked_stage1(flash, pro, tmp_path)
    n = 30
    light = Dsv4Adapter.layout_only(pro.spec)
    with torch.inference_mode():
        rows = light.cache_rows(bridge.mapped_prefix(flash, light, m, _ids(n, seed=2), map_dtype=torch.float32), n)
    plug = arch.for_kind("dsv4")
    f = tmp_path / "masked.safetensors"
    plug.save(f, rows)
    meta = D.Dsv4File(f).meta
    assert meta.extra.get("states") == "masked"
    with open(f, "rb") as fh:
        tensor_bytes = f.stat().st_size - 8 - int.from_bytes(fh.read(8), "little")
    assert plug.file_bytes(light, n, states=False) == tensor_bytes < plug.file_bytes(light, n)
    paged = Paged(pro, dtype)
    lay = _layout(pro, paged, dtype)
    blocks = paged.blocks(n, n + 5)
    lay.fill(paged.caches, str(f), 0, n, paged.slots(blocks, 0, n))
    out = tmp_path / "dump.safetensors"
    lay.dump(paged.caches, str(out), paged.slots(blocks, 0, n))
    back = D.Dsv4File(out).cache_rows()
    states = 0
    for name, (kind, i, g) in lay.layers.items():
        if kind not in D.STATE_KINDS:
            continue
        need = lay._need(kind, i, n)
        pos = torch.arange(n - need, n)
        c = D.cells(paged.caches[name])
        cell = lay._cells(kind, i, paged.slots(blocks, 0, n)[g].cpu(), 0, pos)
        got = c[cell // c.shape[1], cell % c.shape[1]]
        h = got.shape[1] // 2
        assert not got[:, :h].any() and bool((got[:, h:] == MASKED_GATE).all()), (name, kind)
        states += int(need > 0)
    assert states
    for s in ("swa", "csa", "csa_index", "hca"):
        for x, y in zip(rows[s], back[s], strict=True):
            if x is not None and s != "csa_index" and dtype == "bfloat16":
                assert torch.equal(x, y), s
    with pytest.raises(ValueError, match="rows"):     # a full-state file still needs every state row
        bad = dict(rows)
        bad["csa_state"] = [None] * pro.cache.n_layers
        plug.save(tmp_path / "bad.safetensors", bad)
