"""Gemma4Adapter (``kvt/models/gemma4.py``) on tiny random Gemma-4 text models, CPU, float32.

Two configs shaped like the pair (sliding window 8, so every test crosses it):

* ``e2b``: 10 layers (s, s, s, s, f) x 2, 4 query heads, 1 KV head x 16 (full layers 32), separate v_proj, the last 4
  layers KV-shared (own K/V: layers 0..5), per-layer input embeddings, double-wide MLP on the shared layers;
* ``31b``: 6 layers (s, s, f) x 2, 4 query heads, sliding 4 KV heads x 16, full 2 KV heads x 32 with
  ``attention_k_eq_v`` (no v_proj).

Both: proportional RoPE (factor 0.25, theta 1e6) on full layers, default RoPE (theta 1e4) on sliding ones, final logit
soft cap 30, random ``k_norm`` / ``q_norm`` weights (so the derived value is a real test).

Checks: our attention (``GEMMA_IMPL``: lower-right causal + the sliding band, blockwise) equals HF's own sdpa forward
with its own masks (whole and chunked prefill); ``to_slots`` -> ``from_slots`` reproduces the native cache (full layers
whole, sliding layers their last W - 1 positions) and slots; the derived k_eq_v value equals HF's ``v_norm(k_proj h)``;
an identity-mapped prefix (plain and frozen) continues exactly like the native prefill; streamed captures equal one
prefill's slots; the decode state (fills of different lengths, a mapped and a native tail prefix inserted, ring wraps,
an idle row) equals full-sequence forwards; the head's soft cap; TP 2 (gloo) equals TP 1 (logits, local and gathered
slots, decode steps, slot grads through a frozen prefix).

Run on the 1 x B200 pod 2026-10-22 (CPU, with CUDA_VISIBLE_DEVICES= for the gloo TP test): all pass.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

TOL = 1e-5
W = 8
THREADS = 4
SPECIALS = ("<pad>", "<eos>", "<bos>", "<start_of_turn>", "<end_of_turn>")
ROPE_PARAMS = {"sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
               "full_attention": {"rope_type": "proportional", "partial_rotary_factor": 0.25, "rope_theta": 1e6}}
CONFIGS = {
    "e2b": {"num_hidden_layers": 10, "layer_types": (["sliding_attention"] * 4 + ["full_attention"]) * 2,
            "num_key_value_heads": 1, "num_global_key_value_heads": None, "attention_k_eq_v": False,
            "num_kv_shared_layers": 4, "hidden_size_per_layer_input": 8, "use_double_wide_mlp": True},
    "31b": {"num_hidden_layers": 6, "layer_types": (["sliding_attention"] * 2 + ["full_attention"]) * 2,
            "num_key_value_heads": 4, "num_global_key_value_heads": 2, "attention_k_eq_v": True,
            "num_kv_shared_layers": 0, "hidden_size_per_layer_input": 0, "use_double_wide_mlp": False},
}


# ------------------------------------------------------------------------------------------------- tiny models
def _config(name: str):  # noqa: ANN202
    from transformers.models.gemma4.configuration_gemma4 import Gemma4TextConfig

    from tests.fixtures.tiny_models import VOCAB

    c = CONFIGS[name]
    return Gemma4TextConfig(
        vocab_size=VOCAB, vocab_size_per_layer_input=VOCAB, hidden_size=64, intermediate_size=96,
        num_attention_heads=4, head_dim=16, global_head_dim=32, sliding_window=W, rope_parameters=ROPE_PARAMS,
        final_logit_softcapping=30.0, max_position_embeddings=256, tie_word_embeddings=True, pad_token_id=0,
        eos_token_id=1, bos_token_id=2, initializer_range=0.1, rms_norm_eps=1e-6, **c)


def _model(name: str, seed: int = 0):  # noqa: ANN202
    """A random tiny ``Gemma4ForCausalLM`` (fp32; weights bf16-representable; random q / k norm weights)."""
    from transformers.models.gemma4.modeling_gemma4 import Gemma4ForCausalLM

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = Gemma4ForCausalLM(_config(name))
        with torch.no_grad():
            for n, p in model.named_parameters():
                if n.endswith(("k_norm.weight", "q_norm.weight")):
                    p.copy_(1.0 + 0.3 * torch.randn_like(p))
                p.copy_(p.to(torch.bfloat16).float())
    return model.eval()


def _spec(root: Path, name: str, kv: bool = False):  # noqa: ANN202
    from kvt.config.schema import ModelSpec
    from kvt.models.gemma4 import FEATURE, SRC_K, SRC_V, geometry, layout
    from tests.fakes.fake_adapter import QWEN3_SAMPLING
    from tests.fixtures.tiny_models import _write_tokenizer

    cfg = _config(name)
    path = root / name
    path.mkdir(parents=True, exist_ok=True)
    if not (path / "tokenizer.json").exists():
        _write_tokenizer(SimpleNamespace(specials=SPECIALS, pad=0, eos=(1,), bos=2), path)
    feats = {SRC_K: "none", SRC_V: "none"} if kv else {FEATURE: "none"}
    rope = {"k_sw": "half", "v_sw": "none", "k_g": "half"} | feats
    if not cfg.attention_k_eq_v:
        rope["v_g"] = "none"
    return ModelSpec(
        name=f"tiny-gemma4-{name}", hf_id=str(path), revision="0" * 40, adapter="gemma4_kv" if kv else "gemma4",
        adapter_options={},
        tokenizer_id=str(path), tokenizer_revision="0" * 40, chat="gemma4", chat_options={}, thinking="toggle",
        seq_prefix=(), weights="bf16", fp8_bwd_dtype=None, rope=rope, geometry=geometry(layout(cfg)),
        context_max=256, hf_cache="shm", sampling=QWEN3_SAMPLING, weight_gb=0.01, prefill_chunk=None)


def tiny_adapter(root: Path, name: str):  # noqa: ANN201
    from kvt.models.base import Placement
    from kvt.models.gemma4 import Gemma4Adapter

    return Gemma4Adapter.from_model(_spec(root, name), _model(name), {"": "cpu"}, Placement(("cpu",)))


def tiny_kv_adapter(root: Path, name: str = "e2b"):  # noqa: ANN201
    """The KV-feature source kind (``gemma4_kv``) of a tiny config."""
    from kvt.models.base import Placement
    from kvt.models.gemma4 import Gemma4KvAdapter

    return Gemma4KvAdapter.from_model(_spec(root, name, kv=True), _model(name), {"": "cpu"}, Placement(("cpu",)))


def _ids(n: int, seed: int) -> torch.Tensor:
    from tests.fixtures.tiny_models import N_SPECIAL, VOCAB

    return torch.randint(N_SPECIAL, VOCAB, (n,), generator=torch.Generator().manual_seed(seed))


def _rel(got: torch.Tensor, ref: torch.Tensor, scale: torch.Tensor | None = None) -> float:
    got, ref = got.detach().float().cpu(), ref.detach().float().cpu()
    scale = ref if scale is None else scale.detach().float().cpu()
    return float((got - ref).abs().max() / scale.abs().max().clamp_min(1e-12))


@pytest.fixture(params=list(CONFIGS))
def adapter(tmp_path: Path, request: pytest.FixtureRequest):  # noqa: ANN201
    return tiny_adapter(tmp_path, request.param)


def _hf_logits(a, ids: torch.Tensor) -> torch.Tensor:  # noqa: ANN001
    """HF's own forward (sdpa, its own causal / sliding masks, no cache) of ``ids`` [1, T]: logits [T, V]."""
    from kvt.models.gqa import _attn_impl

    with torch.no_grad(), _attn_impl(a.model, "sdpa"):
        return a.model(input_ids=ids, use_cache=False).logits[0]


# ------------------------------------------------------------------------------------------------- forward
def test_attention_matches_hf(adapter) -> None:  # noqa: ANN001
    """Whole and chunked prefills of 30 tokens (> W) under GEMMA_IMPL equal HF's sdpa forward (every position)."""
    ids = _ids(30, 1)[None]
    ref = _hf_logits(adapter, ids)
    whole = adapter.prefill(ids, logits_to_keep=30).logits[0]
    chunked = adapter.prefill(ids, logits_to_keep=30, chunk=7).logits[0]
    assert _rel(whole, ref) < TOL
    assert _rel(chunked, ref) < TOL


def test_softcap_head(adapter) -> None:  # noqa: ANN001
    """The head is the soft-capped lm_head (stage 2 rebuilds teacher logits from it) and the config no longer caps."""
    from kvt.models.gemma4 import SoftcapHead
    from kvt.train.batching import output_head

    head = output_head(adapter)
    assert isinstance(head, SoftcapHead) and adapter.model.config.final_logit_softcapping is None
    assert head.weight is adapter.model.model.embed_tokens.weight
    ids = _ids(12, 2)[None]
    fed: list[torch.Tensor] = []
    hook = head.register_forward_pre_hook(lambda _m, args: fed.append(args[0]))
    try:
        out = adapter.prefill(ids, logits_to_keep=12).logits[0]
    finally:
        hook.remove()
    raw = fed[0][0] @ adapter.model.model.embed_tokens.weight.T
    assert _rel(head(fed[0][0]), out) < TOL
    assert _rel(30.0 * torch.tanh(raw / 30.0), out) < TOL
    assert float(out.abs().max()) < 30.0


# ------------------------------------------------------------------------------------------------- slots
def test_slot_round_trip(adapter) -> None:  # noqa: ANN001
    """to_slots -> from_slots of a 20-token prefill: full layers = the native cache, sliding layers = its last W - 1
    positions (keys after the strip / re-apply round trip, values bitwise); to_slots of the rebuilt cache gives the
    same slots (the sliding ones: their tail) and no h."""
    t = 20
    ids = _ids(t, 3)[None]
    native = adapter.prefill(ids).cache
    s = adapter.to_slots(native)
    lay = adapter.lay
    assert all(s["h"][i] is not None and s["h"][i].shape == (1, t, lay.hidden) for i in range(lay.n_layers))
    for i in range(lay.n_layers):
        if i not in lay.own:
            assert all(s[k][i] is None for k in s if k != "h")
    mapped = {x.name: s[x.name] for x in adapter.cache.slots if x.mapped}
    rebuilt = adapter.from_slots(mapped, positions=torch.arange(t), dtype=torch.float32, frozen=False)
    assert int(rebuilt.get_seq_length()) == t
    for i in lay.own:
        a, b = native.layers[i], rebuilt.layers[i]
        if lay.is_sliding(i):
            assert b.keys.shape[2] == W - 1
            assert _rel(b.keys, a.keys[:, :, -(W - 1):]) < TOL
            assert torch.equal(b.values, a.values[:, :, -(W - 1):])
        else:
            assert _rel(b.keys, a.keys) < TOL
            if lay.k_eq_v:
                assert _rel(b.values, a.values) < 1e-4       # derived (v_norm(content / w))
            else:
                assert torch.equal(b.values, a.values)
    back = adapter.to_slots(rebuilt)
    for name, per in mapped.items():
        for i, x in enumerate(per):
            if x is None:
                continue
            want = x[:, -(W - 1):] if name.endswith("_sw") else x
            assert _rel(back[name][i], want) < TOL, (name, i)
    assert all(h is None for h in back["h"])


def test_kv_features_and_bands(tmp_path: Path) -> None:
    """``gemma4_kv`` source: k_src / v_src = the own-KV layers' RoPE-free K / V (sliding: k_sw / v_sw zero-padded to
    the full layers' width; full: k_g / v_g), no h; the e2b -> 31b routing gives ONE feature group on the own-KV layers
    and reldepth bands of nu own-KV layers nearest t * (S - 1) / (T - 1), nu up to S."""
    from kvt.methods.reldepth_ridge import reldepth_bands
    from kvt.models.base import feature_groups, routing
    from kvt.models.gemma4 import SRC_K, SRC_V, Gemma4Adapter, Gemma4KvAdapter

    src, tgt = tiny_kv_adapter(tmp_path / "kv"), tiny_adapter(tmp_path, "31b")
    lay = src.lay
    assert "h" not in src.cache.slot_names and src.cache.slot(SRC_K).layers == lay.own
    t = 13
    s = src.capture_slots(_ids(t, 9)[None])
    assert "h" not in s
    for i in lay.own:
        k, v = ("k_sw", "v_sw") if lay.is_sliding(i) else ("k_g", "v_g")
        w = s[k][i].shape[-1]
        assert torch.equal(s[SRC_K][i][..., :w], s[k][i]) and torch.equal(s[SRC_V][i][..., :w], s[v][i])
        assert not bool(s[SRC_K][i][..., w:].any()) and s[SRC_K][i].shape == (1, t, src.cache.slot(SRC_K).width)
    route = routing(Gemma4KvAdapter, Gemma4Adapter, src.cache, tgt.cache)
    assert route == {n: (SRC_K, SRC_V) for n in ("k_sw", "v_sw", "k_g")}
    groups = feature_groups(route, src.cache)
    assert len(groups) == 1 and groups[0].layers == lay.own
    n_own = len(lay.own)
    for nu in (1, 2, n_own):
        bands = reldepth_bands(src.cache, tgt.cache, route, groups, nu)
        assert all(len(b) == nu for per in bands.values() for b in per.values())
        assert bands["k_sw"][0][0] == 0 and bands["k_g"][tgt.lay.n_layers - 1][0] == n_own - 1
    with pytest.raises(ValueError):
        reldepth_bands(src.cache, tgt.cache, route, groups, n_own + 1)


def test_kvh_routes_values_to_h(tmp_path: Path) -> None:
    """``gemma4_kvh`` source: v_sw reads h (every layer), k_sw / k_g the own K/V; two feature groups (KV on the own
    layers, h on all), bands of nu layers per group."""
    from kvt.methods.reldepth_ridge import reldepth_bands
    from kvt.models.base import Placement, feature_groups, routing
    from kvt.models.gemma4 import FEATURE, SRC_K, SRC_V, Gemma4Adapter, Gemma4KvhAdapter

    spec = _spec(tmp_path / "kvh", "e2b", kv=True)
    from dataclasses import replace
    spec = replace(spec, adapter="gemma4_kvh", rope={**dict(spec.rope), FEATURE: "none"})
    src = Gemma4KvhAdapter.from_model(spec, _model("e2b"), {"": "cpu"}, Placement(("cpu",)))
    tgt = tiny_adapter(tmp_path, "31b")
    route = routing(Gemma4KvhAdapter, Gemma4Adapter, src.cache, tgt.cache)
    assert route == {"k_sw": (SRC_K, SRC_V), "v_sw": (FEATURE,), "k_g": (SRC_K, SRC_V)}
    groups = feature_groups(route, src.cache)
    assert sorted(len(g.layers) for g in groups) == sorted([len(src.lay.own), src.lay.n_layers])
    s = src.capture_slots(_ids(11, 2)[None])
    assert FEATURE in s and SRC_K in s and all(s[FEATURE][i] is not None for i in range(src.lay.n_layers))
    bands = reldepth_bands(src.cache, tgt.cache, route, groups, 2)
    assert all(len(b) == 2 for per in bands.values() for b in per.values())
    from kvt.methods.reldepth_ridge import band_record
    rec = band_record(bands, route, groups, tgt.cache)                   # keys and values read different groups
    sw = tgt.lay.sliding[-1]
    assert set(rec[str(sw)]) == {"k_sw", "v_sw"} and isinstance(rec[str(tgt.lay.full[0])], list)


def test_derived_value_equals_hf(tmp_path: Path) -> None:
    """k_eq_v full layers: the value derived from the RoPE-free key equals HF's ``v_norm(k_proj(h))`` (h = the
    recorded attention input) and the native cache's value."""
    a = tiny_adapter(tmp_path, "31b")
    ids = _ids(17, 4)[None]
    native = a.prefill(ids).cache
    s = a.to_slots(native)
    for i in a.lay.full:
        attn = a.model.model.layers[i].self_attn
        assert attn.v_proj is None
        derived = a._derived_value(i, s["k_g"][i], torch.float32)
        h = s["h"][i]
        raw = attn.k_proj(h).view(1, h.shape[1], -1, a.lay.hd_g)
        hf = attn.v_norm(raw).transpose(1, 2)
        assert _rel(native.layers[i].values, hf) < TOL
        assert _rel(derived, hf) < 1e-4


def test_mapped_prefix_continues_natively(adapter) -> None:  # noqa: ANN001
    """An identity map (the native slots of a 17-token prefix, > W) rebuilt plain and frozen: the next 9 tokens' logits
    equal the native prefill's; the frozen cache is never extended."""
    t, p = 26, 17
    ids = _ids(t, 5)[None]
    ref = adapter.prefill(ids, logits_to_keep=t - p).logits
    s = adapter.to_slots(adapter.prefill(ids[:, :p]).cache)
    mapped = {x.name: s[x.name] for x in adapter.cache.slots if x.mapped}
    for frozen in (False, True):
        cache = adapter.from_slots(mapped, positions=torch.arange(p), dtype=torch.float32, frozen=frozen)
        out = adapter.forward(ids[:, p:], cache, position_ids=torch.arange(p, t)[None], logits_to_keep=t - p).logits
        assert _rel(out, ref) < 1e-4, frozen
        if frozen:
            assert int(cache.get_seq_length()) == p
            assert all(int(cache.layers[i].keys.shape[2]) == (min(p, W - 1) if adapter.lay.is_sliding(i) else p)
                       for i in adapter.lay.own)


def test_capture_chunks_equal_to_slots(adapter) -> None:  # noqa: ANN001
    """Streamed captures (6-token pieces, stride 2, sliding layers keeping only their tail) equal the slots of one
    prefill at stride 2, h included; capture_slots joins them."""
    ids = _ids(24, 6)[None]
    whole = adapter.to_slots(adapter.prefill(ids).cache, stride=2)
    pieces = list(adapter.capture_chunks(ids, stride=2, chunk=6))
    assert len(pieces) == 4
    joined = adapter.capture_slots(ids, stride=2, chunk=6)
    for name, per in whole.items():
        for i, x in enumerate(per):
            if x is None:
                assert joined[name][i] is None
                continue
            cat = torch.cat([pc[name][i] for pc in pieces], dim=1)
            assert x.shape[1] == 12
            assert _rel(cat, x) < TOL, (name, i)
            assert _rel(joined[name][i], x) < TOL, (name, i)


def test_decoder_cache_keeps_tail(adapter) -> None:  # noqa: ANN001
    """record_inputs off (an eval decoder): sliding layers keep W - 1 positions, no h, same logits."""
    ids = _ids(19, 7)[None]
    ref = adapter.prefill(ids, logits_to_keep=19).logits
    adapter.record_inputs = False
    try:
        out = adapter.prefill(ids, logits_to_keep=19)
    finally:
        adapter.record_inputs = True
    assert _rel(out.logits, ref) < TOL
    assert int(out.cache.get_seq_length()) == 19
    for i in adapter.lay.own:
        assert int(out.cache.layers[i].keys.shape[2]) == (W - 1 if adapter.lay.is_sliding(i) else 19)


# ------------------------------------------------------------------------------------------------- decode state
def _next_logits(a, toks: list[int]) -> torch.Tensor:  # noqa: ANN001
    return a.prefill(torch.tensor([toks]), logits_to_keep=1).logits[0, -1].float()


def test_decode_state_matches_forward(adapter) -> None:  # noqa: ANN001
    """Fills of 5 and 11 tokens, a 13-token mapped prefix inserted and extended by 4, a native tail prefix (decoder
    cache) inserted, then 12 teacher-forced steps (ring wraps; one step with an idle row): every logit row equals the
    full-sequence forward of that row's tokens."""
    st = adapter.new_decode_state(4, 64)
    rows: dict[int, list[int]] = {0: _ids(5, 10).tolist(), 1: _ids(11, 11).tolist()}
    got = st.fill([0, 1], [torch.tensor(rows[0]), torch.tensor(rows[1])])
    for j in (0, 1):
        assert _rel(got[j], _next_logits(adapter, rows[j])) < 1e-4
    pre = _ids(13, 12).tolist()
    s = adapter.to_slots(adapter.prefill(torch.tensor([pre])).cache)
    mapped = {x.name: s[x.name] for x in adapter.cache.slots if x.mapped}
    st.insert(2, adapter.from_slots(mapped, positions=torch.arange(13), dtype=adapter.dtype, frozen=False), 13)
    tail = _ids(4, 13).tolist()
    rows[2] = pre + tail
    assert _rel(st.extend(2, torch.tensor(tail)), _next_logits(adapter, rows[2])) < 1e-4
    adapter.record_inputs = False                   # a decoder's native prefix: sliding tails only
    try:
        rows[3] = _ids(10, 14).tolist()
        st.insert(3, adapter.prefill(torch.tensor([rows[3]])).cache, 10)
    finally:
        adapter.record_inputs = True
    last = torch.stack([_next_logits(adapter, rows[j]) for j in range(4)])
    for step in range(12):
        active = torch.ones(4, dtype=torch.bool)
        if step == 3:
            active[1] = False
        tok = last.argmax(-1)
        out = st.step(tok, active)
        for j in range(4):
            if bool(active[j]):
                rows[j].append(int(tok[j]))
                ref = _next_logits(adapter, rows[j])
                assert _rel(out[j], ref) < 1e-4, (step, j)
                last[j] = ref
    assert st.lengths().tolist() == [len(rows[j]) for j in range(4)]


# ------------------------------------------------------------------------------------------------- tensor parallel
@pytest.fixture(scope="module")
def kvt_roots(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """KVT_HOT / KVT_DURABLE on tmp dirs (inherited by the spawned ranks)."""
    base = tmp_path_factory.mktemp("kvt_roots_tp_gemma4")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        yield base


@pytest.fixture(scope="module")
def tiny_root(tmp_path_factory: pytest.TempPathFactory, kvt_roots: Path) -> Path:
    """Tiny checkpoints (save_pretrained of the HF model: ``model.layers.*`` keys, tied head omitted)."""
    root = tmp_path_factory.mktemp("tiny_tp_gemma4")
    for name in CONFIGS:
        _spec(root, name)
        _model(name).save_pretrained(str(root / name))
    return root


def _tp_adapters(root: Path, name: str):  # noqa: ANN202
    from kvt.dist.shard import tp_placement
    from kvt.models.base import Placement
    from kvt.models.gemma4 import Gemma4Adapter, load_text_model

    spec = _spec(root, name)
    out = []
    for place in (Placement(devices=("cpu",)), tp_placement()):
        model, dmap = load_text_model(spec, place, dtype=torch.float32)
        out.append(Gemma4Adapter.from_model(spec, model, dmap, place))
    return out[0], out[1]


def _cols(plan, name: str, head_dim: int) -> slice | None:  # noqa: ANN001
    from kvt.dist.shard_deltanet import slot_plan

    sub = slot_plan(plan, name)
    return None if sub is None else slice(sub.kv.start * head_dim, sub.kv.stop * head_dim)


def _tp_rank(rank: int, root: str, name: str) -> dict[str, float]:
    """One rank: TP1 vs this rank's shard (module doc); {what: relative error}."""
    from kvt.dist import tp
    from kvt.dist.shard import kv_slice
    from kvt.dist.shard_deltanet import gather_slots, slot_plan

    ref, sh = _tp_adapters(Path(root), name)
    plan = sh.tp
    assert plan is not None and ref.tp is None
    whole = {s.name: s for s in ref.cache.slots}
    errs: dict[str, float] = {}
    total, prefix = 30, 19
    ids = _ids(total, 3)[None]
    pos = torch.arange(total)[None]
    r = ref.forward(ids, ref.new_cache(1), position_ids=pos, logits_to_keep=0)
    s = sh.forward(ids, sh.new_cache(1), position_ids=pos, logits_to_keep=0)
    errs["logits"] = _rel(s.logits, r.logits)
    rs, ss = ref.to_slots(r.cache), sh.to_slots(s.cache)
    gs = gather_slots(ss, plan)
    for k, per in rs.items():
        for layer, a in enumerate(per):
            if a is None:
                continue
            cols = _cols(plan, k, whole[k].head_dim)
            errs[f"slot {k}{layer}"] = _rel(ss[k][layer], a if cols is None else a[..., cols], a)
            errs[f"gathered {k}{layer}"] = _rel(gs[k][layer], a)
    states = [a.new_decode_state(2, 64) for a in (ref, sh)]
    got = [st.fill([0, 1], [_ids(6, 11), _ids(12, 12)]) for st in states]
    errs["decode fill"] = _rel(got[1], got[0])
    last = got[0]
    for step in range(10):
        outs = [st.step(last.argmax(-1), torch.ones(2, dtype=torch.bool)) for st in states]
        errs[f"decode step {step}"] = _rel(outs[1], outs[0])
        last = outs[0]
    with torch.no_grad():
        pre = ref.to_slots(ref.forward(ids[:, :prefix], ref.new_cache(1), position_ids=pos[:, :prefix]).cache)
    mapped = [x.name for x in ref.cache.slots if x.mapped]
    grads = []
    for a, mine in ((ref, False), (sh, True)):
        a.train_mode = True
        leaf = {}
        for k in mapped:
            cols = _cols(plan, k, whole[k].head_dim) if mine else None
            leaf[k] = [None if t is None else (t if cols is None else t[..., cols]).detach().clone().requires_grad_()
                       for t in pre[k]]
        cache = a.from_slots(leaf, positions=pos[0, :prefix], dtype=torch.float32, frozen=True)
        out = a.forward(ids[:, prefix:], cache, position_ids=pos[:, prefix:], logits_to_keep=0)
        w = torch.linspace(0.5, 1.5, out.logits.shape[1])[None, :, None]
        (out.logits.float().log_softmax(-1)[..., :8] * w).sum().backward()
        grads.append(leaf)
    for k in mapped:
        sub = slot_plan(plan, k)
        cols = _cols(plan, k, whole[k].head_dim)
        owners = torch.tensor([kv_slice(sub.n_kv, tp.world, q).start for q in range(tp.world)])
        for layer, (a, b) in enumerate(zip(grads[0][k], grads[1][k], strict=True)):
            if a is None or a.grad is None:
                continue
            every = tp.all_gather(b.grad[None], dim=0)
            summed = every[owners == sub.kv.start].sum(0) if tp.world > sub.n_kv else b.grad
            errs[f"grad {k}{layer}"] = _rel(summed, a.grad[..., cols], a.grad)
    return errs


@pytest.mark.parametrize("name", list(CONFIGS))
def test_tp2_equals_tp1(tiny_root: Path, name: str) -> None:
    """TP 2 on gloo: e2b replicates its single KV head on both ranks, 31b splits 4 sliding / 2 full KV heads."""
    from kvt.dist.launch import spawn

    for rank, errs in enumerate(spawn(_tp_rank, 2, "gloo", str(tiny_root), name, threads=THREADS)):
        bad = {k: v for k, v in errs.items() if not v <= (2e-4 if k.startswith("grad") else TOL)}
        assert not bad, f"rank {rank}: {bad}"


def _random_e2b_31b_map(src, tgt, seed: int = 0):  # noqa: ANN001, ANN202
    """A random uncentred SlotMap e2b (gemma4_kv) -> 31b: every target layer of k_sw / v_sw / k_g reads every own-KV
    source layer's k_src then v_src (nu = all)."""
    from kvt.maps.artifact import SlotLayerMap, SlotMap
    from kvt.models.gemma4 import SRC_K, SRC_V

    g = torch.Generator().manual_seed(seed)
    own = src.lay.own
    inputs = tuple((i, SRC_K) for i in own) + tuple((i, SRC_V) for i in own)
    d_in = 2 * len(own) * src.cache.slot(SRC_K).width
    layers = []
    for name in ("k_sw", "v_sw", "k_g"):
        s = tgt.cache.slot(name)
        for t in s.layers:
            w = torch.randn(d_in, s.width, generator=g) * d_in ** -0.5
            layers.append(SlotLayerMap(t, name, inputs, s.heads, w, None, None))
    return SlotMap({}, {}, tgt.lay.n_layers, tuple(layers), {})


def test_mapped_cache_maps_only_the_sliding_tail(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """``mapped_cache`` maps the sliding slots on their last W - 1 source rows only (``slot_rows``) and the full slots
    on every row: the cache, and the next tokens' logits through it, equal those of mapping every row (SlotMap plain,
    TrainableMap frozen; the map is row-wise: float tiling noise only)."""
    from kvt.maps import bridge
    from kvt.maps.trainable import TrainableMap
    from kvt.models.base import ModelAdapter
    from tests.stage2.conftest import distill_cfg

    src, tgt = tiny_kv_adapter(tmp_path / "kv"), tiny_adapter(tmp_path, "31b")
    assert tgt.slot_rows("k_sw", 30) == W - 1 and tgt.slot_rows("k_g", 30) == 30 and tgt.slot_rows("v_sw", 5) == 5
    sm = _random_e2b_31b_map(src, tgt)
    torch.manual_seed(0)
    tm = TrainableMap(sm, distill_cfg(adapter="lowrank").adapter, [s.name for s in tgt.cache.slots if s.trainable])
    with torch.no_grad():
        for prm in tm.parameters():
            prm.add_(torch.randn(prm.shape, generator=torch.Generator().manual_seed(9)) * 0.05)
    t, p = 31, 23                                   # p > W: the sliding tail is a strict suffix
    ids = _ids(t, 11)[None]
    slots = bridge.source_slots(src, ids[:, :p])
    calls: list[int] = []
    real = bridge.map_slots

    def spy(part, mapper, **kw):  # noqa: ANN001, ANN003, ANN202
        calls.append(int(next(x for per in part.values() for x in per if x is not None).shape[1]))
        return real(part, mapper, **kw)

    def run(mapper, dtype, frozen: bool) -> torch.Tensor:  # noqa: ANN001
        cache = bridge.mapped_cache(slots, mapper, tgt, positions=torch.arange(p), map_dtype=dtype, frozen=frozen)
        return tgt.forward(ids[:, p:], cache, position_ids=torch.arange(p, t)[None], logits_to_keep=t - p).logits

    monkeypatch.setattr(bridge, "map_slots", spy)
    with torch.no_grad():
        tail = [run(sm, torch.float32, False), run(tm, None, True)]
    assert sorted(set(calls)) == [W - 1, p]                     # the sliding slots saw W - 1 rows, the full slots p
    monkeypatch.setattr(type(tgt), "slot_rows", ModelAdapter.slot_rows)   # every slot on every row (the old path)
    with torch.no_grad():
        full = [run(sm, torch.float32, False), run(tm, None, True)]
    for a, b in zip(tail, full, strict=True):
        assert _rel(a, b) < 1e-4                    # fp32 GEMM tiling over fewer rows only
