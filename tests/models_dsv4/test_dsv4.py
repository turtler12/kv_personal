"""DeepSeek-V4 adapter (``kvt.models.dsv4``) on CPU: the pinned real configs' geometry and TP dims, tiny V4-Flash /
V4-Pro checkpoints for the slot round trip (the receiver's own slots rebuild its cache: continuation logits equal
native, bitwise), strides, frozen (stage-2) prefixes, native chat heads through the block fallback, the weightless
receiver, the stage-1 moments + type-band solve and a stage-2 step on the tiny Flash -> Pro pair, and the chat format
(rendered as encoding/encoding_dsv4.py renders it)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from kvt.config.load import load_model
from kvt.config.schema import LowRankAdapter, ReldepthRidgeConfig
from kvt.evals.arms import MappedPrefix
from kvt.maps import bridge, tokfeat
from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.maps.trainable import TrainableMap
from kvt.methods.base import Stage1Context, stage1_plugin
from kvt.methods.reldepth_ridge import band_record, type_abs_depth_bands
from kvt.models import chat
from kvt.models.base import Placement, feature_groups, routing
from kvt.models.dsv4 import CSA_INDEX, STATE_SLOTS, Dsv4Adapter, Dsv4Rows, cache_spec
from kvt.models.placement import kv_bytes_per_token, tp_dims
from kvt.stats.capture import capture_moments
from kvt.store.checkpoint import Checkpoint
from kvt.train.batching import recompute_layers
from tests.fixtures.tiny_models import TinyModel, build
from tests.stage1 import tokfeat_checks as tc
from tests.stage1.stage1_helpers import SPEED, docset

DATA = Path(__file__).parent / "data"
CPU = Placement(devices=("cpu",))
BOS, USER, ASSIST, EOS = "<｜begin▁of▁sentence｜>", "<｜User｜>", "<｜Assistant｜>", "<｜end▁of▁sentence｜>"


@pytest.fixture(scope="module")
def fx(tmp_path_factory: pytest.TempPathFactory) -> dict[str, TinyModel]:
    root = tmp_path_factory.mktemp("tiny")
    return {n: build(n, root) for n in ("dsv4_flash", "dsv4_pro")}


def _load(f: TinyModel, monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Dsv4Adapter:
    monkeypatch.setenv("KVT_HOT", str(tmp_path / "hot"))
    monkeypatch.setenv("KVT_DURABLE", str(tmp_path / "durable"))
    return Dsv4Adapter.load(f.spec, CPU)


@pytest.fixture
def flash(fx, monkeypatch, tmp_path) -> Dsv4Adapter:  # noqa: ANN001
    return _load(fx["dsv4_flash"], monkeypatch, tmp_path)


@pytest.fixture
def pro(fx, monkeypatch, tmp_path) -> Dsv4Adapter:  # noqa: ANN001
    return _load(fx["dsv4_pro"], monkeypatch, tmp_path)


def _ids(f: TinyModel, n: int, seed: int = 0) -> torch.Tensor:
    return torch.tensor([[*f.start_ids, *f.ids(n - len(f.start_ids), seed).tolist()]])


# ------------------------------------------------------------------------------------------------- real configs
@pytest.mark.parametrize("name, layers, rank_gb", [("deepseek-v4-flash", 43, 41.5), ("deepseek-v4-pro", 61, 218.0)])
def test_real_geometry_and_tp(name: str, layers: int, rank_gb: float) -> None:
    from transformers import DeepseekV4Config

    cfg = DeepseekV4Config.from_dict(json.loads((DATA / f"{name}.config.json").read_text()))
    spec = load_model(name)
    cs = cache_spec(spec, cfg)
    assert cs.n_layers == layers and cs.slot("swa").rope.rope_interleave
    assert cs.slot("csa").rope.theta == 160_000.0 and cs.slot("csa").rope.scaling["factor"] == 16
    assert not cs.slot(CSA_INDEX).trainable and not cs.slot("idx_state").trainable and all(cs.slot(s).rope is None for s in STATE_SLOTS)
    assert ("swa_main" in cs.slot_names) == (name.endswith("flash"))
    d = tp_dims(cfg, spec.weights)
    assert d.mode(4) == "heads" and d.kv_heads is None and d.shards_as_source(4)
    assert d.rank_bytes(spec.weight_gb * 1e9, 4) / 1e9 == pytest.approx(rank_gb, abs=1.0)
    assert kv_bytes_per_token(spec, 32768) < kv_bytes_per_token(spec)    # the windowed tails amortise


@pytest.mark.parametrize("name", ["deepseek-v4-flash", "deepseek-v4-pro"])
def test_weight_gb_matches_meta_build(name: str) -> None:
    """``weight_gb`` (safetensors headers minus MTP) = a meta build of the pinned config with FP4 experts (1%); the mHC
    head has a placement rule (a layer-split device map)."""
    from transformers import DeepseekV4Config

    from kvt.models import placement as P

    spec = load_model(name)
    cfg = DeepseekV4Config.from_dict(json.loads((DATA / f"{name}.config.json").read_text()))
    mb = P.module_bytes(P.meta_model(cfg, spec), spec.weights)
    total = sum(mb.layers) + sum(b for _, b in mb.first) + sum(b for _, b in mb.last)
    assert abs(total / P.GB - spec.weight_gb) <= 0.01 * spec.weight_gb
    assert "model.hc_head" in dict(mb.last)


def test_fp8_build_keeps_the_bf16_head() -> None:
    """The pinned FP8 config, as the adapter fixes it, builds ``lm_head`` bf16 (stored bf16; an empty
    ``modules_to_not_convert`` would drop the quantizer's default skips and load it as FP8 with no scale)."""
    from transformers import DeepseekV4Config

    from kvt.dist.mla import meta_model
    from kvt.models.dsv4 import BF16_IN_CKPT
    from kvt.models.mla_dsa import fix_fp8_config

    cfg = DeepseekV4Config.from_dict(json.loads((DATA / "deepseek-v4-flash.config.json").read_text()))
    assert fix_fp8_config(cfg, BF16_IN_CKPT)
    m = meta_model(cfg, dtype=torch.bfloat16, attn="eager")
    assert m.lm_head.weight.dtype == torch.bfloat16
    assert m.model.layers[2].self_attn.compressor.kv_proj.weight.dtype == torch.bfloat16
    assert m.model.layers[2].self_attn.q_a_proj.weight.dtype == torch.float8_e4m3fn


def test_head_slots_of_a_sharded_receiver_are_whole() -> None:
    """A TP DeepSeek-V4 receiver's head slots are stored as they are (its one K=V head is replicated on every rank)."""
    from types import SimpleNamespace

    from kvt.maps.bridge import _whole_heads

    slots = {"swa": [torch.ones(1, 3, 8)], "csa": [None]}
    rec = SimpleNamespace(tp=SimpleNamespace(world=4, n_kv=1), kind="dsv4", spec=SimpleNamespace(name="v4"))
    assert _whole_heads(rec, slots) is slots   # type: ignore[arg-type]


def test_pair_routing_and_bands() -> None:
    from transformers import DeepseekV4Config

    caches = {n: cache_spec(load_model(n), DeepseekV4Config.from_dict(json.loads((DATA / f"{n}.config.json")
                                                                                   .read_text())))
              for n in ("deepseek-v4-flash", "deepseek-v4-pro")}
    src, tgt = caches["deepseek-v4-flash"], caches["deepseek-v4-pro"]
    route = routing("dsv4", "dsv4", src, tgt)
    assert route["swa"] == ("swa", "swa_main") and route[CSA_INDEX] == ("csa", CSA_INDEX)
    back = routing("dsv4", "dsv4", tgt, src)                       # V4-Pro has no sliding-only layer: "?" drops it
    assert back["swa"] == ("swa",) and back["swa_main"] == ("swa",)
    groups = feature_groups(route, src)
    assert sorted(g.name for g in groups) == sorted(["swa+swa_main", "csa+csa_index", "hca", "csa_state",
                                                     "idx_state", "hca_state"])
    bands = type_abs_depth_bands(src, tgt, route, groups, 8)
    rec = band_record(bands, route, groups, tgt)
    assert rec["0:hca"] == [3, 5, 7, 9, 11, 13, 15, 17]           # Pro's HCA layers 0, 1 read Flash's first HCA layers
    assert all(i % 2 == 0 and i >= 2 for i in rec["60:csa"]) and rec["60:swa"][0] == 42


# ------------------------------------------------------------------------------------------------- slot round trip
@pytest.mark.parametrize("n", [5, 16, 30, 33])
def test_own_slots_rebuild_the_cache(flash: Dsv4Adapter, pro: Dsv4Adapter, fx, n: int) -> None:  # noqa: ANN001
    """from_slots(to_slots(prefill)) continues exactly as the native cache (window, blocks, buffers, overlap)."""
    for a, f in ((flash, fx["dsv4_flash"]), (pro, fx["dsv4_pro"])):
        ids = _ids(f, n + 7)
        with torch.no_grad():
            native = a.prefill(ids[:, :n])
            slots = a.to_slots(native.cache)
            assert all(x is None or x.shape[1] == n for per in slots.values() for x in per)
            rebuilt = a.from_slots(slots, positions=torch.arange(n), dtype=a.dtype, frozen=False)
            pos = torch.arange(n, n + 7)[None]
            want = a.forward(ids[:, n:], native.cache, position_ids=pos, logits_to_keep=7).logits
            got = a.forward(ids[:, n:], rebuilt, position_ids=pos, logits_to_keep=7).logits
        assert torch.equal(got, want), (a.spec.name, n)


def _hf_state(cache):  # noqa: ANN001, ANN202
    """Every tensor / count the HF cache layers hold, per layer."""
    out = []
    for layer in cache.layers:
        d = {"keys": layer.keys, "len": layer.cumulative_length}
        for attr in ("compressed_kv", "buffer_kv", "buffer_gate", "overlap_kv", "overlap_gate", "entry_count"):
            for k, v in getattr(layer, attr, {}).items():
                d[f"{attr}.{k}"] = v
        out.append(d)
    return out


@pytest.mark.parametrize("n", [5, 16, 30, 33])
def test_rebuilt_cache_holds_the_native_tensors(flash: Dsv4Adapter, pro: Dsv4Adapter, fx, n: int) -> None:  # noqa: ANN001
    """from_slots(to_slots(prefill)) writes exactly the HF cache state of the prefill: window, compressor AND indexer
    blocks, buffers, overlaps, counts (the dense tiny indexer leaves the indexer rows out of the logits)."""
    for a, f in ((flash, fx["dsv4_flash"]), (pro, fx["dsv4_pro"])):
        with torch.no_grad():
            native = a.prefill(_ids(f, n)).cache
            rebuilt = a.from_slots(a.to_slots(native), positions=torch.arange(n), dtype=a.dtype, frozen=False)
        for i, (x, y) in enumerate(zip(_hf_state(native), _hf_state(rebuilt), strict=True)):
            assert x.keys() == y.keys(), (a.spec.name, i)
            for k, u in x.items():
                v = y[k]
                if torch.is_tensor(u) and torch.is_tensor(v):
                    assert torch.equal(u, v), (a.spec.name, n, i, k)
                else:
                    assert u == v or (u is None and v is not None and v.numel() == 0), (a.spec.name, n, i, k, u, v)


@pytest.mark.parametrize("n", [30, 41])
def test_sparse_indexer_round_trip(pro: Dsv4Adapter, fx, n: int) -> None:  # noqa: ANN001
    """With top-2 indexer selection the indexer rows decide the logits: rebuilt = native bitwise, and scrambling the
    indexer keys changes them."""
    for layer in pro.decoder_layers():
        if layer.self_attn.compressor is not None and getattr(layer.self_attn.compressor, "indexer", None) is not None:
            layer.self_attn.compressor.indexer.index_topk = 2
    ids = _ids(fx["dsv4_pro"], n + 7)
    pos = torch.arange(n, n + 7)[None]
    with torch.no_grad():
        native = pro.prefill(ids[:, :n]).cache
        slots = pro.to_slots(native)
        bad = {s: [x.flip(1) if s == CSA_INDEX and x is not None else x for x in per] for s, per in slots.items()}
        rebuilt = pro.from_slots(slots, positions=torch.arange(n), dtype=pro.dtype, frozen=False)
        wrong = pro.from_slots(bad, positions=torch.arange(n), dtype=pro.dtype, frozen=False)
        logits = [pro.forward(ids[:, n:], c, position_ids=pos, logits_to_keep=7).logits for c in (native, rebuilt, wrong)]
    assert torch.equal(logits[1], logits[0]) and not torch.equal(logits[2], logits[0])


def test_to_slots_refuses_unrecorded_rows(pro: Dsv4Adapter, fx) -> None:  # noqa: ANN001
    ids = _ids(fx["dsv4_pro"], 30)
    with torch.no_grad():
        native = pro.prefill(ids[:, :24]).cache
        rebuilt = pro.from_slots(pro.to_slots(native), positions=torch.arange(24), dtype=pro.dtype, frozen=False)
        with pytest.raises(ValueError, match="no recorded rows"):
            pro.to_slots(rebuilt)
        pro.record_inputs = False
        try:
            with pytest.raises(ValueError, match="no recorded rows"):
                pro.to_slots(pro.prefill(ids).cache)
            pro.forward(ids[:, 24:], native, position_ids=torch.arange(24, 30)[None])   # not recorded
        finally:
            pro.record_inputs = True
        with pytest.raises(ValueError, match="a forward ran without recording"):
            pro.to_slots(native)
        pro.forward(ids[:, 24:], rebuilt, position_ids=torch.arange(24, 30)[None])
        with pytest.raises(ValueError, match="stale"):
            pro.cache_rows(rebuilt, 30)
        with pytest.raises(ValueError, match="whole"):
            pro.cache_rows(pro.prefill(ids).cache, 20)


def test_strided_capture(pro: Dsv4Adapter, fx) -> None:  # noqa: ANN001
    ids = _ids(fx["dsv4_pro"], 34)
    with torch.no_grad():
        full = pro.to_slots(pro.prefill(ids).cache)
        two = pro.capture_slots(ids, stride=2)
        four = pro.to_slots(pro.prefill(ids).cache, stride=4)
        chunked = pro.capture_slots(ids, stride=2, chunk=8)
    for s, per in two.items():                    # chunking moves bf16 rounding only
        for x, y in zip(per, chunked[s], strict=True):
            if x is not None:
                assert (x.float() - y.float()).abs().max() <= 0.05 * x.float().abs().max().clamp_min(1e-6), s
    for s, per in full.items():
        for x, y, z in zip(per, two[s], four[s], strict=True):
            if x is not None:
                assert torch.equal(x[:, ::2], y) and torch.equal(x[:, ::4], z), s
    with torch.no_grad(), pytest.raises(ValueError, match="multiple of the recorded stride"):
        pro.to_slots(_strided_cache(pro, ids, 2), stride=3)


def _strided_cache(a: Dsv4Adapter, ids: torch.Tensor, stride: int):  # noqa: ANN202
    a._rec_stride = stride
    try:
        return a.prefill(ids).cache
    finally:
        a._rec_stride = 1


def test_no_padding_or_shifted_feeds(pro: Dsv4Adapter, fx) -> None:  # noqa: ANN001
    ids = _ids(fx["dsv4_pro"], 10)
    with torch.no_grad(), pytest.raises(ValueError, match="positions must continue"):
        pro.forward(ids, pro.new_cache(), position_ids=torch.arange(1, 11)[None])
    with torch.no_grad(), pytest.raises(ValueError, match="no padded"):
        pro.forward(ids, pro.new_cache(), position_ids=torch.arange(10)[None],
                    attention_mask=torch.tensor([[0] + [1] * 9]))
    with pytest.raises(NotImplementedError, match="vLLM"):
        pro.new_decode_state(2, 64)


def test_frozen_prefix_carries_grads_and_stays_put(pro: Dsv4Adapter, fx) -> None:  # noqa: ANN001
    """A grad-carrying prefix (stage 2): same logits as the plain cache, gradients reach every slot it reads, and a
    second forward (activation recompute) sees the same prefix."""
    n, k = 30, 6
    ids = _ids(fx["dsv4_pro"], n + k)
    with torch.no_grad():
        slots = pro.to_slots(pro.prefill(ids[:, :n]).cache)
        plain = pro.from_slots(slots, positions=torch.arange(n), dtype=pro.dtype, frozen=False)
        want = pro.forward(ids[:, n:], plain, position_ids=torch.arange(n, n + k)[None], logits_to_keep=k).logits
    leaf = {s: [None if x is None else x.float().clone().requires_grad_() for x in per] for s, per in slots.items()}
    cache = pro.from_slots(leaf, positions=torch.arange(n), dtype=pro.dtype, frozen=True)
    pos = torch.arange(n, n + k)[None]
    with recompute_layers(pro.decoder_layers(), enabled=True):
        got = pro.forward(ids[:, n:], cache, position_ids=pos, logits_to_keep=k).logits
    again = pro.forward(ids[:, n:], cache, position_ids=pos, logits_to_keep=k).logits
    assert torch.equal(got.detach(), again.detach())
    assert (got.float() - want.float()).abs().max() <= 0.02 * want.float().abs().max()
    got.float().square().mean().backward()
    for s in ("swa", "csa", "hca", "csa_state", "hca_state"):
        g = [x.grad for x in leaf[s] if x is not None and x.grad is not None]
        assert g and all(torch.isfinite(t).all() for t in g) and any(t.abs().sum() > 0 for t in g), s
    for s in (CSA_INDEX, "idx_state"):             # the indexer only picks top-k blocks: no gradient path
        assert all(x.grad is None or not x.grad.any() for x in leaf[s] if x is not None), s
        assert not pro.cache.slot(s).trainable


# ------------------------------------------------------------------------------------------------- mapped prefixes
def _self_map(a: Dsv4Adapter, scale: float = 1.0, noise: float = 0.0) -> SlotMap:
    g = torch.Generator().manual_seed(0)
    layers = [SlotLayerMap(target_layer=t, target_slot=s.name, inputs=((t, s.name),), heads=s.heads,
                           W=scale * torch.eye(s.width) + noise * torch.randn(s.width, s.width, generator=g),
                           x_mean=None, y_mean=None)
              for s in a.cache.slots for t in s.layers]
    ident = a.spec.identity()
    return SlotMap(source=ident, receiver=ident, n_target_layers=a.cache.n_layers, layers=tuple(layers), meta={})


@pytest.mark.parametrize("chunk", [None, 8])
def test_identity_map_with_native_head_is_the_native_cache(pro: Dsv4Adapter, fx, chunk) -> None:  # noqa: ANN001
    """The receiver mapped onto itself with the identity, its chat head native: the head never closes a block, so every
    first block column there is the zero row and the block comes from its last (mapped) column; rows equal native."""
    f = fx["dsv4_pro"]
    ids = _ids(f, 29)
    head = list(ids[0, :3].tolist())
    p = MappedPrefix(key="k", ids=tuple(ids[0].tolist()), source=pro, slot_map=_self_map(pro), map_dtype="fp32",
                     head=tuple(head))
    with torch.inference_mode():
        mapped = p.build(pro, chunk)
        native = pro.prefill(ids)
    a, b = pro.cache_rows(native.cache, 29), pro.cache_rows(mapped, 29)
    for s in a:
        for x, y in zip(a[s], b[s], strict=True):
            if x is not None:
                tol = 1e-2 if chunk is None else 0.05     # a chunked source prefill: bf16 rounding of the chunks
                assert x.shape == y.shape and (x.float() - y.float()).abs().max() <= tol * x.float().abs().max(), s


@pytest.mark.parametrize("chunk", [None, 8])
def test_layout_only_receiver_writes_the_same_rows(pro: Dsv4Adapter, fx, chunk) -> None:  # noqa: ANN001
    f = fx["dsv4_pro"]
    light = Dsv4Adapter.layout_only(f.spec)
    assert light.weightless and light.model is None and light.cache == pro.cache and light.dtype == pro.dtype
    ids = _ids(f, 31, seed=3)
    head = list(f.start_ids) + [int(ids[0, 1])]
    sm = _self_map(pro, 0.9, 0.01)
    with pytest.raises(FileNotFoundError, match="kvt.gen.vllm heads"):
        MappedPrefix(key="k", ids=tuple(ids[0].tolist()), source=pro, slot_map=sm, map_dtype="fp32",
                     head=tuple(head)).build(light, chunk)
    bridge.save_head_slots(pro, head)

    def rows(receiver: Dsv4Adapter):  # noqa: ANN202
        p = MappedPrefix(key="k", ids=tuple(ids[0].tolist()), source=pro, slot_map=sm, map_dtype="fp32",
                         head=tuple(head))
        with torch.inference_mode():
            return receiver.cache_rows(p.build(receiver, chunk), 31)

    ref, got = rows(pro), rows(light)
    assert isinstance(MappedPrefix(key="k", ids=tuple(ids[0].tolist()), source=pro, slot_map=sm, map_dtype="fp32",
                                   head=tuple(head)).build(light, chunk), Dsv4Rows)
    assert ref.keys() == got.keys()
    for s in ref:
        for x, y in zip(ref[s], got[s], strict=True):
            assert (x is None) == (y is None)
            if x is not None:
                assert x.dtype == y.dtype and torch.equal(x, y), s
    with pytest.raises(RuntimeError, match="no weights"):
        light.prefill(ids)


# ------------------------------------------------------------------------------------------------- stage 1 + 2
def _stage1(src: Dsv4Adapter, tgt: Dsv4Adapter, root: Path, nu: int = 2):  # noqa: ANN202
    route = routing(src.kind, tgt.kind, src.cache, tgt.cache)
    groups = tokfeat.with_tokens(feature_groups(route, src.cache), tc.KIND, int(tc.emb_of(src).shape[1]))
    tokfeat.enable(src, tc.KIND)
    docs = docset(4, 2, lengths=(40, 37, 44), vocab=97)
    box: dict[str, object] = {}

    def moments():  # noqa: ANN202
        if "m" not in box:
            box["m"] = capture_moments(src, tgt, docs, route, groups, stride=2, target_cov=False,
                                       ckpt=Checkpoint("dsv4", {"t": 1}, root=root / "mom"), speed=SPEED,
                                       log=lambda s: None)
        return box["m"]

    ctx = Stage1Context(pair=None, map_name="test", method=None, src_spec=src.spec,  # type: ignore[arg-type]
                        tgt_spec=tgt.spec, src_cache=src.cache, tgt_cache=tgt.cache, routing=route, groups=groups,
                        docs=lambda: docs, moments=moments, models=lambda: (src, tgt),
                        ckpt=Checkpoint("job", {"t": 1}, root=root / "fit"), speed=SPEED, log=lambda s: None)
    cfg = ReldepthRidgeConfig(nu=nu, token_features=tc.KIND, docs=tc.DOCS, lam=0.01, center=False,
                              intercept={"*": "none"}, band="type_abs_depth")
    return stage1_plugin("reldepth_ridge")().fit(cfg, ctx)


def test_stage1_moments_and_type_band_solve(flash: Dsv4Adapter, pro: Dsv4Adapter, tmp_path: Path) -> None:
    m, rec = _stage1(flash, pro, tmp_path)
    want = {(t, s.name) for s in pro.cache.mapped_slots for t in s.layers}
    assert {(lm.target_layer, lm.target_slot) for lm in m.layers} == want
    assert any(":" in k for k in rec["bands"])                       # per-type groups: per-slot bands
    for lm in m.layers:
        assert torch.isfinite(lm.W).all()
        reads = {s for _, s in lm.inputs}
        assert tokfeat.TOK in reads
        kind = {"swa": {"swa", "swa_main"}, "csa": {"csa"}, CSA_INDEX: {"csa", CSA_INDEX}, "hca": {"hca"}}
        assert reads - {tokfeat.TOK} <= kind.get(lm.target_slot, {lm.target_slot}), (lm.target_slot, reads)
    ids = torch.tensor([[0, *range(20, 60)]])
    with torch.inference_mode():
        cache = bridge.mapped_prefix(flash, pro, m, ids, map_dtype=torch.float32)
        out = pro.forward(torch.tensor([[61, 62]]), cache, position_ids=torch.tensor([[41, 42]]), logits_to_keep=2)
    assert torch.isfinite(out.logits).all()


def test_stage2_step(flash: Dsv4Adapter, pro: Dsv4Adapter, tmp_path: Path) -> None:
    """One KL step of a low-rank adapter on the stage-1 map: the student = the receiver on the mapped (grad-carrying)
    context, the teacher = the receiver's own prefill; finite gradients on the trainable slots only, loss moves."""
    base, _ = _stage1(flash, pro, tmp_path)
    trainable = [s.name for s in pro.cache.mapped_slots if s.trainable]
    tm = TrainableMap(base, LowRankAdapter(rank=4, init_std=0.05, alpha=None, train_means=False), trainable)
    opt = torch.optim.AdamW(tm.parameters(), lr=1e-2)
    ctx_ids = torch.tensor([[0, *range(20, 56)]])
    cont = torch.tensor([[60, 61, 62, 63, 64]])
    n, k = ctx_ids.shape[1], cont.shape[1]
    pos = torch.arange(n, n + k)[None]
    with torch.no_grad():
        teacher = pro.prefill(torch.cat([ctx_ids, cont], dim=1), logits_to_keep=k).logits.float().log_softmax(-1)
        src = bridge.source_slots(flash, ctx_ids)

    def loss() -> torch.Tensor:
        cache = bridge.mapped_cache(src, tm, pro, positions=torch.arange(n), map_dtype=None, frozen=True)
        with recompute_layers(pro.decoder_layers(), enabled=True):
            student = pro.forward(cont, cache, position_ids=pos, logits_to_keep=k).logits.float().log_softmax(-1)
        return (teacher.exp() * (teacher - student)).sum(-1).mean()

    l0 = loss()
    l0.backward()
    grads = {n_: p.grad for n_, p in tm.named_parameters()}
    assert grads and all(g is not None and torch.isfinite(g).all() for g in grads.values())
    assert any(float(g.abs().sum()) > 0 for g in grads.values())
    assert not any(CSA_INDEX in n_ or "idx_state" in n_ for n_ in grads)
    opt.step()
    opt.zero_grad()
    with torch.no_grad():
        l1 = loss()
    assert torch.isfinite(l1) and float(l1) != float(l0.detach())


# ------------------------------------------------------------------------------------------------- chat
def test_chat_format_matches_encoding_dsv4() -> None:
    """Strings as encoding_dsv4.encode_messages renders them (chat mode = "</think>" opening, thinking = "<think>";
    earlier assistant turns lose their reasoning and close with EOS; effort max = its system prefix)."""
    fmt = chat.chat_format("dsv4", {"effort": "high"})
    assert fmt.turn("hi", thinking=False) == f"{BOS}{USER}hi{ASSIST}</think>"
    assert fmt.turn("hi", thinking=True) == f"{BOS}{USER}hi{ASSIST}<think>"
    hist = [chat.Message("user", "hi there"), chat.Message("assistant", "Hello!", "r1")]
    text = fmt.render(hist, thinking=True, then_user=True) + USER + "1+1=?" + fmt.assistant_open(True)
    assert text == f"{BOS}{USER}hi there{ASSIST}</think>Hello!{EOS}{USER}1+1=?{ASSIST}<think>"
    assert fmt.render(hist, thinking=True) == f"{BOS}{USER}hi there{ASSIST}<think>r1</think>Hello!{EOS}"
    assert fmt.render(hist[:1] + [chat.Message("assistant", "Hello!")], thinking=False) == \
        f"{BOS}{USER}hi there{ASSIST}</think>Hello!{EOS}"
    mx = chat.chat_format("dsv4", {"effort": "max"})
    assert mx.turn("hi", thinking=True).startswith(BOS + "Reasoning Effort: Absolute maximum")
    assert mx.turn("hi", thinking=False) == f"{BOS}{USER}hi{ASSIST}</think>"
    assert fmt.join_turn("r", "c", thinking=True) == "r</think>c"
