"""GqaAdapter beyond the contract suite: goldens from the old code (custom tf-4.57 Ministral3 class, rwridge mass,
attn_calib probe, select_k o_proj inputs), fp32 exactness of every numeric path on the tiny families, decode-state
bookkeeping, and the refusals (unknown model type, geometry, sliding window)."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from kvt.maps.artifact import SlotLayerMap, SlotMap
from kvt.models.gqa import GqaAdapter, load_text_model
from tests.models_gqa.conftest import CPU, GOLDEN, local_spec, ministral3_spec, rel

FP32 = 1e-5
GQA_TINY = ("qwen3", "mistral3", "ernie4_5", "ernie4_5_moe")


def _fp32(spec) -> GqaAdapter:  # noqa: ANN001
    model, dmap = load_text_model(spec, CPU, dtype=torch.float32)
    return GqaAdapter.from_model(spec, model, dmap, CPU)


# ------------------------------------------------------------------------------------------------- goldens
def test_ministral3_native_matches_old_custom_class() -> None:
    """tf5 native ministral3 (yarn 1.416 + Llama-4 beta 0.1 from position 16) == the old tf-4.57 custom class, fp32."""
    g = load_file(str(GOLDEN / "ministral3_old.safetensors"))
    a = _fp32(ministral3_spec(GOLDEN / "ministral3"))
    out = a.forward(g["ids"], a.new_cache(1), position_ids=torch.arange(g["ids"].shape[1])[None], logits_to_keep=0)
    assert rel(out.logits, g["logits"]) <= 1e-5
    late = slice(16, None)     # the query-scaled positions alone
    assert rel(out.logits[:, late], g["logits"][:, late]) <= 1e-5


@pytest.fixture(scope="module")
def qwen_tf4() -> tuple[GqaAdapter, dict[str, torch.Tensor], dict[str, str]]:
    path = GOLDEN / "qwen3_tf4"
    spec = local_spec(path, name="golden-qwen3-tf4", geometry={"layers": 3, "kv_heads": 2, "head_dim": 16})
    with safe_open(str(GOLDEN / "qwen3_old.safetensors"), framework="pt") as f:
        meta = f.metadata()
    return GqaAdapter.load(spec, CPU), load_file(str(GOLDEN / "qwen3_old.safetensors")), meta


def test_attention_mass_matches_old_rwridge(qwen_tf4) -> None:  # noqa: ANN001
    a, g, meta = qwen_tf4
    rw = json.loads(meta["rw"])
    m = a.attention_mass(g["ids"], query_every=rw["query_every"], min_gap=rw["min_gap"], sinks=rw["sinks"],
                         stride=rw["stride"], query_block=rw["query_block"])
    assert m.shape == g["mass"].shape and m.dtype == torch.float32
    assert rel(m, g["mass"]) <= 1e-5


def test_attention_probe_matches_old_attn_calib(qwen_tf4) -> None:  # noqa: ANN001
    a, g, meta = qwen_tf4
    T, tail = g["ids"].shape[1], int(meta["tail"])
    layers = tuple(int(x) for x in meta["probe_layers"].split(","))
    p = a.attention_probe(g["ids"], layers, torch.arange(T - tail, T))
    for j, layer in enumerate(layers):
        for name, got in (("q", p.q[j]), ("k", p.k[j]), ("v", p.v[j]), ("o", p.o[j])):
            ref = g[f"{name}{layer}"]
            assert got.shape == ref.shape and got.dtype == ref.dtype, f"{name}{layer}"
            assert rel(got, ref) <= 1e-3, f"{name}{layer}: {rel(got, ref):.3g}"
    assert p.scaling == pytest.approx(16 ** -0.5)


def test_o_proj_inputs_match_old_attention_capture(qwen_tf4) -> None:  # noqa: ANN001
    a, g, _ = qwen_tf4
    got = a.o_proj_inputs(g["ids"], a.new_cache(1), range(3))
    for layer in range(3):
        assert got[layer].dtype == torch.float32 and got[layer].shape == g[f"oproj_in{layer}"].shape
        assert rel(got[layer], g[f"oproj_in{layer}"]) <= 1e-3


# ------------------------------------------------------------------------------------------------- fp32 exactness
@pytest.fixture(scope="module", params=GQA_TINY)
def fp32_case(request: pytest.FixtureRequest, tiny):  # noqa: ANN001, ANN201
    fx = tiny(request.param)
    return fx, _fp32(fx.spec), fx.reference(torch.float32)


def test_fp32_paths_are_exact(fp32_case) -> None:  # noqa: ANN001
    """Native prefill, chunked prefill, slot round trip + identity map, frozen prefix and left padding all equal the
    HF reference in fp32 (the contract suite checks them at bf16 tolerance)."""
    fx, a, ref = fp32_case
    T, tail = 30, 3
    seq = fx.ids(T, 1)[None]
    with torch.no_grad():
        want = ref(input_ids=seq).logits
    assert rel(a.prefill(seq, logits_to_keep=0).logits, want) <= FP32
    a.prefill_chunk = 7
    try:
        assert rel(a.prefill(seq, logits_to_keep=5).logits, want[:, -5:]) <= FP32
    finally:
        a.prefill_chunk = None
    slots = a.to_slots(a.prefill(seq[:, :T - tail]).cache)
    ident = SlotMap(source=a.spec.identity(), receiver=a.spec.identity(), n_target_layers=a.cache.n_layers,
                    layers=tuple(SlotLayerMap(target_layer=i, target_slot=s.name, inputs=((i, s.name),), heads=s.heads,
                                              W=torch.eye(s.width), x_mean=None, y_mean=None)
                                 for s in a.cache.slots for i in s.layers), meta={})
    for frozen in (False, True):
        cache = a.from_slots(ident.apply(slots, dtype=torch.float32), positions=torch.arange(T - tail),
                             dtype=torch.float32, frozen=frozen)
        out = a.forward(seq[:, T - tail:], cache, position_ids=torch.arange(T - tail, T)[None], logits_to_keep=tail)
        assert rel(out.logits, want[:, -tail:]) <= FP32, f"frozen={frozen}"
        if frozen:
            assert cache.get_seq_length() == T - tail, "a frozen prefix is never extended"
    short = fx.ids(17, 2)
    ids = torch.cat([torch.full((1, T - 17), fx.pad_id), short[None]], 1)
    batch = torch.cat([ids, seq])
    mask = (torch.arange(T)[None] >= torch.tensor([[T - 17], [0]])).long()
    out = a.prefill(batch, attention_mask=mask, logits_to_keep=1)
    with torch.no_grad():
        alone = ref(input_ids=short[None]).logits[:, -1]
    assert rel(out.logits[0, -1], alone[0]) <= FP32 and rel(out.logits[1, -1], want[0, -1]) <= FP32


def test_fp32_decode_state_matches_full_forwards(fp32_case) -> None:  # noqa: ANN001
    """Every step's logits of every slot (incl. a refill, an idle slot and a finished slot) equal a full forward of
    that slot's sequence, in fp32."""
    fx, a, ref = fp32_case
    prompts = {0: fx.ids(15, 3), 1: fx.ids(9, 4), 2: fx.ids(12, 5)}
    ds = a.new_decode_state(3, 40)
    seqs: dict[int, torch.Tensor] = {}

    def start(slot: int) -> None:
        p = prompts[slot]
        ds.insert(slot, a.prefill(p[None, :-2]).cache, len(p) - 2)
        logits = ds.extend(slot, p[-2:])
        with torch.no_grad():
            want = ref(input_ids=p[None]).logits[0, -1]
        assert rel(logits, want) <= FP32
        seqs[slot] = torch.cat([p, logits.argmax()[None]])

    start(0)
    start(2)
    for t in range(6):
        if t == 2:
            start(1)
        active = torch.tensor([s in seqs and (s != 2 or t < 4) for s in range(3)])
        frozen_rows = {s: (ds._layers[0].keys[s].clone(), int(ds.lengths()[s])) for s in range(3) if not active[s]}
        ids = torch.tensor([int(seqs[s][-1]) if s in seqs else 0 for s in range(3)])
        logits = ds.step(ids, active)
        for s in range(3):
            if not active[s]:
                keys, n = frozen_rows[s]
                assert torch.equal(ds._layers[0].keys[s][:, :n], keys[:, :n]) and int(ds.lengths()[s]) == n
                continue
            with torch.no_grad():
                want = ref(input_ids=seqs[s][None]).logits[0, -1]
            assert rel(logits[s], want) <= FP32, f"slot {s} step {t}"
            seqs[s] = torch.cat([seqs[s], logits[s].argmax()[None]])


def test_fp32_probe_is_the_models_attention(fp32_case) -> None:  # noqa: ANN001
    """o = softmax(q k^T * scaling, causal) v W_o^T per query, in fp32 (the query includes ministral3's beta scale)."""
    fx, a, _ = fp32_case
    T = 30
    ids = fx.ids(T, 6)[None]
    qpos = torch.tensor([3, 17, 25, T - 1])
    p = a.attention_probe(ids, (0, a.cache.n_layers - 1), qpos)
    for j in range(2):
        q, k, v, o, w_o = p.q[j], p.k[j], p.v[j], p.o[j], p.w_o[j]
        g = q.shape[0] // k.shape[0]
        s = torch.einsum("hqd,htd->hqt", q, k.repeat_interleave(g, 0)) * p.scaling
        s = s.masked_fill(torch.arange(T)[None, None] > qpos[None, :, None], float("-inf"))
        att = torch.einsum("hqt,htd->qhd", s.softmax(-1), v.repeat_interleave(g, 0)).reshape(len(qpos), -1)
        assert rel(att @ w_o.T, o) <= FP32


# ------------------------------------------------------------------------------------------------- bookkeeping
def test_decode_state_capacity_and_refusals(tiny) -> None:  # noqa: ANN001
    fx = tiny("qwen3")
    a = GqaAdapter.load(fx.spec, CPU)
    ds = a.new_decode_state(2, 10)
    assert ds.capacity == 127 and not ds.graphable         # 10 + scratch rounded up to 128 columns (one flex block)
    with pytest.raises(ValueError):
        ds.insert(0, a.prefill(fx.ids(5, 0)[None]).cache, 128)
    ds.insert(0, a.prefill(fx.ids(124, 0)[None]).cache, 124)
    with pytest.raises(ValueError):
        ds.extend(0, fx.ids(4, 1))
    with pytest.raises(IndexError):
        ds.evict(2)
    ds.evict(0)
    assert ds.lengths().tolist() == [0, 0]


def test_slots_strip_in_fp32_and_shifted_caches(tiny) -> None:  # noqa: ANN001
    """B1: bf16 slots == the float32 strip rounded once. B2: a cache built at shifted positions is marked (to_slots
    needs positions, the decode state refuses it). R3: load stored the self-check."""
    fx = tiny("qwen3")
    a = GqaAdapter.load(fx.spec, CPU)
    assert a.dtype == torch.bfloat16 and set(a.rope_provenance["slots"]) == {"k"}
    cache = a.prefill(fx.ids(12, 0)[None]).cache
    k = cache.layers[1].keys
    want = a.codec.strip(k.float(), torch.arange(12)).to(k.dtype)
    assert torch.equal(a.to_slots(cache)["k"][1], want.transpose(1, 2).reshape(1, 12, -1))
    shifted = a.from_slots(a.to_slots(cache), positions=torch.arange(12) + 5, dtype=a.dtype, frozen=False)
    with pytest.raises(ValueError, match="positions"):
        a.to_slots(shifted)
    with pytest.raises(ValueError, match="B2"):
        a.new_decode_state(1, 20).insert(0, shifted, 12)


def test_compile_step_routes_step_through_forward(tiny) -> None:  # noqa: ANN001
    """compile_step: refused on a non-graphable state; otherwise ``step`` (not ``extend``) calls the given forward.
    MoE families never graph."""
    from kvt.models.gqa import FAMILIES

    assert not FAMILIES["ernie4_5_moe"].graphs
    fx = tiny("qwen3")
    a = GqaAdapter.load(fx.spec, CPU)
    ds = a.new_decode_state(2, 20)
    with pytest.raises(NotImplementedError):
        ds.compile_step(a.model.forward)
    calls = []
    ds.graphable = True     # CPU stand-in for a single-GPU dense state

    def forward(**kw):  # noqa: ANN003, ANN202
        calls.append(1)
        return a.model.forward(**kw)

    ds.compile_step(forward)
    ref = a.new_decode_state(2, 20)
    for state in (ds, ref):
        state.insert(0, a.prefill(fx.ids(6, 1)[None]).cache, 6)
        state.extend(0, fx.ids(2, 2))
    assert not calls
    ids, active = torch.tensor([5, 0]), torch.tensor([True, False])
    assert torch.equal(ds.step(ids, active)[0], ref.step(ids, active)[0]) and calls == [1]


def test_mistral_tokenizer_prepends_bos_only_on_request() -> None:
    a = GqaAdapter.load(ministral3_spec(GOLDEN / "ministral3"), CPU)
    bos = a.tok.bos_token_id
    assert bos == 1
    assert a.tok("t20 t21").input_ids == [bos, 20, 21]
    assert a.tok("t20 t21", add_special_tokens=False).input_ids == [20, 21]


def test_refusals(tiny) -> None:  # noqa: ANN001
    from transformers import LlamaConfig

    fx = tiny("qwen3")
    with pytest.raises(ValueError, match="unsupported model_type 'llama'"):
        GqaAdapter.cache_spec_for(fx.spec, LlamaConfig(num_hidden_layers=3, num_attention_heads=4,
                                                       num_key_value_heads=2, hidden_size=64))
    cfg = fx.hf_config()
    bad = local_spec(fx.path, name="bad-geometry", geometry={"layers": 3, "kv_heads": 4, "head_dim": 16})
    with pytest.raises(ValueError, match="geometry"):
        GqaAdapter.cache_spec_for(bad, cfg)
    with pytest.raises(ValueError, match="rope"):
        GqaAdapter.cache_spec_for(local_spec(fx.path, name="bad-rope", geometry=dict(fx.spec.geometry),
                                             rope="none"), cfg)
    cfg.sliding_window = 8
    with pytest.raises(ValueError, match="sliding_window"):
        GqaAdapter.cache_spec_for(fx.spec, cfg)
    with pytest.raises(ValueError, match="fp8_native"):
        load_text_model(SimpleNamespace(weights="fp8_native", name="x"), CPU)  # type: ignore[arg-type]
