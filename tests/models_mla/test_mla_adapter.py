"""MlaDsaAdapter beyond the shared contract (agent B-mla), CPU, tiny GLM fixtures: geometry checks, fp32 exactness
(chunked = one pass with SPARSE DSA selection active, static decode state = HF generate, absorbed = expanded decode
steps), the frozen prefix, attention_mass against a brute-force eager reference, and o_proj inputs."""

from __future__ import annotations

import dataclasses

import pytest
import torch
from mla_helpers import CPU, assert_greedy, greedy_decode, load, rel, tiny

from kvt.models.mla_dsa import MlaDsaAdapter, decode_selfcheck
from tests.fixtures.tiny_models import TinyModel

GLM = ("glm4_moe_lite", "glm_moe_dsa", "glm_moe_dsa_sparse")


@pytest.fixture(scope="module", autouse=True)
def roots(tmp_path_factory: pytest.TempPathFactory):  # noqa: ANN201
    base = tmp_path_factory.mktemp("kvt_roots")
    with pytest.MonkeyPatch.context() as mp:
        mp.setenv("KVT_HOT", str(base / "hot"))
        mp.setenv("KVT_DURABLE", str(base / "durable"))
        yield base


@pytest.fixture(scope="module")
def fixtures(tmp_path_factory: pytest.TempPathFactory) -> dict[str, TinyModel]:
    root = tmp_path_factory.mktemp("tiny")
    return {n: tiny(n, root) for n in GLM}


_ADAPTERS: dict[tuple[str, bool, int | None], MlaDsaAdapter] = {}


def adapter(fixtures: dict[str, TinyModel], name: str, *, fp32: bool = True, chunk: int | None = None
            ) -> MlaDsaAdapter:
    key = (name, fp32, chunk)
    if key not in _ADAPTERS:
        _ADAPTERS[key] = load(fixtures[name], fp32=fp32, prefill_chunk=chunk)
    return _ADAPTERS[key]


def ids(n: int, seed: int) -> torch.Tensor:
    return torch.randint(16, 97, (n,), generator=torch.Generator().manual_seed(seed))


# ------------------------------------------------------------------------------------------------- geometry
def test_geometry_and_rope_are_checked(fixtures: dict[str, TinyModel]) -> None:
    fx = fixtures["glm_moe_dsa"]
    cfg = fx.hf_config()
    assert MlaDsaAdapter.cache_spec_for(fx.spec, cfg) == fx.expected
    bad = dataclasses.replace(fx.spec, geometry={**fx.spec.geometry, "index_layers": 3})
    with pytest.raises(ValueError, match="geometry"):
        MlaDsaAdapter.cache_spec_for(bad, cfg)
    with pytest.raises(ValueError, match="rope must name"):
        MlaDsaAdapter.cache_spec_for(dataclasses.replace(fx.spec, rope={"rope_k": "half", "latent": "none"}), cfg)
    with pytest.raises(ValueError, match="serves"):
        MlaDsaAdapter.cache_spec_for(fx.spec, tiny_qwen_config())


def tiny_qwen_config():  # noqa: ANN201
    from transformers import Qwen3Config

    return Qwen3Config(num_hidden_layers=1, hidden_size=16, num_attention_heads=2, num_key_value_heads=1, head_dim=8)


def test_slot_naming_inversion(fixtures: dict[str, TinyModel]) -> None:
    """HF caches the latent under ``keys`` and the rope key under ``values``: latent = keys (exactly), rope_k =
    the RoPE-stripped values; the index slot exists only on the indexer's full layers."""
    a = adapter(fixtures, "glm_moe_dsa", fp32=False)
    with torch.no_grad():
        cache = a.prefill(ids(13, 0)[None]).cache
    slots = a.to_slots(cache)
    for i, layer in enumerate(cache.layers):
        assert torch.equal(slots["latent"][i], layer.keys[:, 0])
        assert slots["rope_k"][i].shape[-1] == layer.values.shape[-1] == a.cache.slot("rope_k").width
        assert (slots["index"][i] is not None) == (i in a.cache.slot("index").layers)


# ------------------------------------------------------------------------------------------------- fp32 exactness
@pytest.mark.parametrize("name", GLM)
def test_chunked_prefill_exact_fp32(fixtures: dict[str, TinyModel], name: str) -> None:
    """fp32, sparse selection active on glm_moe_dsa_sparse: chunked (5, 16) = one pass (logits and every slot,
    indexer keys included)."""
    a = adapter(fixtures, name)
    seq = ids(37, 1)[None]
    with torch.no_grad():
        full = a.prefill(seq, logits_to_keep=6)
        ref = a.to_slots(full.cache)
        for chunk in (5, 16):
            ac = adapter(fixtures, name, chunk=chunk)
            out = ac.prefill(seq, logits_to_keep=6)
            assert rel(out.logits, full.logits) < 1e-5, chunk
            got = ac.to_slots(out.cache)
            for s, per in ref.items():
                for x, y in zip(got[s], per, strict=True):
                    assert (x is None) == (y is None)
                    if x is not None:
                        assert rel(x, y) < 1e-5, (chunk, s)


@pytest.mark.parametrize("name", GLM)
def test_decode_state_equals_generate_fp32(fixtures: dict[str, TinyModel], name: str) -> None:
    """fp32: greedy continuous batching on the static decode state (2 slots, refills, extend tails) = HF generate
    token for token (near-ties of the reference allowed), sparse DSA included."""
    from transformers import GenerationConfig

    a = adapter(fixtures, name)
    ref = fixtures[name].reference(torch.float32)
    ref.generation_config = GenerationConfig(eos_token_id=None, pad_token_id=0)
    prompts = [ids(n, 20 + n).tolist() for n in (9, 23, 14, 6)]
    budgets = [10, 4, 8, 12]
    for tail in (0, 2):
        got = greedy_decode(a, prompts, budgets, slots=2, tail=tail)
        for j, (p, b) in enumerate(zip(prompts, budgets, strict=True)):
            gc = GenerationConfig(do_sample=False, max_new_tokens=b, min_new_tokens=b, output_logits=True,
                                  return_dict_in_generate=True, pad_token_id=0)
            with torch.no_grad():
                o = ref.generate(torch.tensor([p]), generation_config=gc)
            want = o.sequences[0, len(p):].tolist()
            assert_greedy(got[j], want, torch.cat(o.logits).float(), torch.float32, f"{name} job {j} tail {tail}")


@pytest.mark.parametrize("name", GLM)
def test_absorbed_decode_equals_expanded(fixtures: dict[str, TinyModel], name: str) -> None:
    """Teacher-forced decode-state steps (absorbed one-query attention on the static buffers) = native DynamicCache
    steps (transformers expand_kv path): fp32 float tolerance; bf16 within bf16 noise."""
    assert decode_selfcheck(adapter(fixtures, name), ids(21, 2), n_new=5)["rel_err"] < 1e-5
    assert decode_selfcheck(adapter(fixtures, name, fp32=False), ids(21, 2), n_new=5)["rel_err"] < 0.05


def test_decode_state_idle_slots_unchanged(fixtures: dict[str, TinyModel]) -> None:
    """A step with an inactive slot leaves its buffers and length untouched (it writes the scratch column)."""
    a = adapter(fixtures, "glm_moe_dsa")
    ds = a.new_decode_state(2, 16)
    with torch.no_grad():
        for s, n in ((0, 7), (1, 5)):
            ds.insert(s, a.prefill(ids(n, 30 + s)[None]).cache, n)
    before = [(lay.lat[1, :16].clone(), lay.rk[1, :16].clone()) for lay in ds._layers]
    ds.step(torch.tensor([20, 21]), torch.tensor([True, False]))
    assert ds.lengths().tolist() == [8, 5]
    for lay, (lat, rk) in zip(ds._layers, before, strict=True):
        assert torch.equal(lay.lat[1, :16], lat) and torch.equal(lay.rk[1, :16], rk)
    with pytest.raises(ValueError, match="capacity"):
        ds.extend(0, ids(9, 3))


def test_frozen_prefix_does_not_grow(fixtures: dict[str, TinyModel]) -> None:
    """from_slots(frozen=True): forwards return cat(prefix, new) but never store it (a re-run sees the same prefix);
    frozen=False extends in place."""
    a = adapter(fixtures, "glm_moe_dsa")
    seq = ids(15, 4)
    with torch.no_grad():
        slots = a.to_slots(a.prefill(seq[None, :11]).cache)
        frozen = a.from_slots(slots, positions=torch.arange(11), dtype=torch.float32, frozen=True)
        one = a.forward(seq[None, 11:], frozen, position_ids=torch.arange(11, 15)[None], logits_to_keep=4).logits
        two = a.forward(seq[None, 11:], frozen, position_ids=torch.arange(11, 15)[None], logits_to_keep=4).logits
        assert frozen.get_seq_length() == 11 and torch.equal(one, two)
        plain = a.from_slots(slots, positions=torch.arange(11), dtype=torch.float32, frozen=False)
        three = a.forward(seq[None, 11:], plain, position_ids=torch.arange(11, 15)[None], logits_to_keep=4).logits
    assert plain.get_seq_length() == 15 and rel(three, one) < 1e-6


# ------------------------------------------------------------------------------------------------- attention mass
def _eager_mass(fx: TinyModel, seq: torch.Tensor, *, query_every: int, min_gap: int, sinks: int,
                stride: int) -> torch.Tensor:
    """Brute force: eager attention probabilities of the HF model (dense selection: index_topk > T), summed over
    heads, sampled queries and stride windows."""
    from transformers import AutoModelForCausalLM

    m = AutoModelForCausalLM.from_pretrained(str(fx.path), dtype=torch.float32, attn_implementation="eager").eval()
    with torch.no_grad():
        att = m(input_ids=seq, output_attentions=True).attentions
    T = seq.shape[1]
    qpos = torch.arange(min_gap, T, query_every)
    keys = torch.arange(T)
    elig = (keys[None, :] <= qpos[:, None] - min_gap).float()
    n = -(-T // stride)
    out = torch.zeros(len(att), n * stride)
    for i, p in enumerate(att):
        out[i, :T] = (p[0][:, qpos].sum(0) * elig).sum(0)
    out[:, :sinks] = 0
    return out.view(len(att), 1, n, stride).sum(-1)


@pytest.mark.parametrize("name", ("glm4_moe_lite", "glm_moe_dsa"))
def test_attention_mass_matches_eager_probs(fixtures: dict[str, TinyModel], name: str) -> None:
    seq = ids(26, 5)[None]
    kw = dict(query_every=3, min_gap=4, sinks=2, stride=3)
    ref = _eager_mass(fixtures[name], seq, **kw)
    for chunk in (None, 7):
        got = adapter(fixtures, name, chunk=chunk).attention_mass(seq, query_block=2, **kw)
        assert got.shape == ref.shape and got.dtype == torch.float32
        assert rel(got, ref) < 1e-4, chunk


def test_attention_mass_edge_cases(fixtures: dict[str, TinyModel]) -> None:
    a = adapter(fixtures, "glm4_moe_lite")
    short = a.attention_mass(ids(4, 6)[None], query_every=2, min_gap=8, sinks=0, stride=3, query_block=4)
    assert short.shape == (a.cache.n_layers, 1, 2) and not short.any()
    with pytest.raises(ValueError):
        a.attention_mass(ids(4, 6)[None], query_every=0, min_gap=1, sinks=0, stride=1, query_block=1)


# ------------------------------------------------------------------------------------------------- misc
def test_o_proj_inputs_and_hidden(fixtures: dict[str, TinyModel]) -> None:
    a = adapter(fixtures, "glm_moe_dsa")
    seq = ids(9, 7)[None]
    with torch.no_grad():
        got = a.o_proj_inputs(seq, a.new_cache(1), (0, 3))
        out = a.forward(seq, a.new_cache(1), position_ids=torch.arange(9)[None], hidden_layers=(3, 1))
    heads = a.model.config.num_attention_heads * a.model.config.v_head_dim
    assert [tuple(x.shape) for x in got] == [(1, heads)] * 2
    assert [tuple(h.shape) for h in out.hidden] == [(1, 9, a.model.config.hidden_size)] * 2
    assert not torch.equal(out.hidden[0], out.hidden[1])


def test_grad_context_is_null_for_bf16(fixtures: dict[str, TinyModel]) -> None:
    from contextlib import nullcontext

    assert isinstance(adapter(fixtures, "glm4_moe_lite").grad_context(), nullcontext)


def test_load_refuses_mismatched_weights(fixtures: dict[str, TinyModel]) -> None:
    fx = fixtures["glm4_moe_lite"]
    with pytest.raises(ValueError, match="not FP8"):
        MlaDsaAdapter.load(dataclasses.replace(fx.spec, weights="fp8_native", fp8_bwd_dtype="bf16"),
                           CPU)


# ------------------------------------------------------------------------------------------------- stage-2 memory
def _prefix_grads(a: MlaDsaAdapter, seq: torch.Tensor, split: int) -> list[torch.Tensor]:
    with torch.no_grad():
        slots = a.to_slots(a.prefill(seq[None, :split]).cache)
    leaves = {s.name: [None if t is None else t.clone().requires_grad_(s.trainable) for t in slots[s.name]]
              for s in a.cache.slots}
    cache = a.from_slots(leaves, positions=torch.arange(split), dtype=torch.float32, frozen=True)
    out = a.forward(seq[None, split:], cache, position_ids=torch.arange(split, len(seq))[None],
                    logits_to_keep=len(seq) - split)
    out.logits.float().square().mean().backward()
    return [t.grad for s in a.cache.slots if s.trainable for t in leaves[s.name] if t is not None]


def test_indexers_without_grad_keep_the_gradients(fixtures: dict[str, TinyModel]) -> None:
    """Sparse DSA selection active: the no_grad indexers give the same prefix gradients as autograd through them."""
    a = adapter(fixtures, "glm_moe_dsa_sparse")
    seq = ids(30, 11)
    ixs = [lay.self_attn.indexer for lay in a.decoder_layers() if lay.self_attn.indexer is not None]
    assert ixs and all("forward" in ix.__dict__ for ix in ixs)
    got = _prefix_grads(a, seq, 22)
    wrapped = [ix.__dict__.pop("forward") for ix in ixs]
    try:
        ref = _prefix_grads(a, seq, 22)
    finally:
        for ix, f in zip(ixs, wrapped, strict=True):
            ix.forward = f
    assert len(got) == len(ref) > 0 and all(torch.equal(g, r) for g, r in zip(got, ref, strict=True))


def test_stage2_memory_terms(fixtures: dict[str, TinyModel]) -> None:
    """Per prefix token: every layer's K copy + kv_b_proj output (K_nope + V); per (prefix, cont) pair: one mask entry
    per layer; a recompute plan and a no-grad (held-out) forward reserve one layer's share."""
    from kvt.data.base import Example
    from kvt.train.batching import footprint

    a = adapter(fixtures, "glm_moe_dsa", fp32=False)
    c, item = a.model.config, a.dtype.itemsize
    kv = c.num_hidden_layers * c.num_attention_heads * (2 * c.qk_nope_head_dim + c.qk_rope_head_dim + c.v_head_dim)
    assert a.stage2_saved_bytes() == (kv * item, c.num_hidden_layers * item)
    fp, bare = footprint(a, a, probe=True), footprint(a, a, probe=False)
    assert (fp.saved_prefix, fp.saved_pair, fp.layers) == (*a.stage2_saved_bytes(), c.num_hidden_layers)
    e = Example(id="x", prefix=tuple(range(40)), cont=tuple(range(8)), thinking=False, group="x")
    saved = 40 * (fp.saved_prefix + 8 * fp.saved_pair)
    assert fp.example(e, recompute=False) - saved == 40 * fp.prefix + 8 * fp.cont
    assert fp.example(e, recompute=True) - 40 * fp.prefix - 8 * fp.cont_recompute == -(-saved // c.num_hidden_layers)
    held = fp.example(e, recompute=False, grad=False) - 40 * fp.prefix - 8 * fp.cont
    assert saved > 0 and held == -(-saved // c.num_hidden_layers)
    assert (bare.saved_prefix, bare.saved_pair) == (0, 0)
    assert bare.example(e, recompute=False, grad=False) == bare.example(e, recompute=False)
