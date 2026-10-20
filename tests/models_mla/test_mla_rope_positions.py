"""MlaDsaAdapter RoPE and position handling (agent R2-mla; DECISIONS #24 B2 / R2 / R3 / R5, ext A2 #2 / #6), CPU,
tiny GLM fixtures:

* R5: both slots' RopeSpec carry ``rope_interleave`` (GLM-4.7-Flash per ``config.rope_interleave``, GLM-5.3 always),
  and ``routing`` refuses a pair whose interleave differs; the absorbed decode follows the same rule;
* R2 / R3: the codecs' frequencies are the rotary module's, and ``load`` stores the self-check report;
* B2: a cache fed left-padded or at shifted positions (or built by ``from_slots`` at shifted positions) is marked;
  ``to_slots`` then needs ``positions``, which it really uses (a wrong position changes the strip); right padding is
  not marked; the decode state refuses a marked prefix;
* a wrong convention is refused at load; the variant table and the declared ``ROUTES`` / ``SLOT_SCHEME``.
"""

from __future__ import annotations

import dataclasses

import pytest
import torch
from mla_helpers import CPU, load, model_config, rel, tiny

from kvt.models.base import routing
from kvt.models.mla_absorb import rotate
from kvt.models.mla_dsa import (
    SHIFTED_ATTR,
    VARIANTS,
    MlaDsaAdapter,
    index_layers,
    is_shifted,
    rope_interleave,
    variant,
)
from kvt.models.rope import RopeSelfCheckError, inv_freq_sha, model_rotary
from tests.fixtures.tiny_models import TinyModel

GLM = ("glm4_moe_lite", "glm_moe_dsa")
BF16_SLOT_TOL = 2e-2
FP32_SLOT_TOL = 1e-4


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


_ADAPTERS: dict[tuple[str, bool], MlaDsaAdapter] = {}


def adapter(fixtures: dict[str, TinyModel], name: str, *, fp32: bool = False) -> MlaDsaAdapter:
    if (name, fp32) not in _ADAPTERS:
        _ADAPTERS[name, fp32] = load(fixtures[name], fp32=fp32)
    return _ADAPTERS[name, fp32]


def ids(n: int, seed: int) -> torch.Tensor:
    return torch.randint(16, 97, (n,), generator=torch.Generator().manual_seed(seed))


def flash_config(fx: TinyModel, interleave: bool):  # noqa: ANN201
    cfg = model_config(fx.path)
    cfg.rope_interleave = interleave
    return cfg


# ------------------------------------------------------------------------------------------------- R5 / variants
def test_rope_interleave_in_both_slots(fixtures: dict[str, TinyModel]) -> None:
    for name in GLM:
        spec = MlaDsaAdapter.cache_spec_for(fixtures[name].spec, fixtures[name].hf_config())
        ropes = [s.rope for s in spec.slots if s.rope is not None]
        assert len(ropes) == (2 if name == "glm_moe_dsa" else 1)
        assert all(r.rope_interleave for r in ropes)
    fx = fixtures["glm4_moe_lite"]
    off = MlaDsaAdapter.cache_spec_for(fx.spec, flash_config(fx, False))
    assert off.slot("rope_k").rope.rope_interleave is False


def test_routing_refuses_mixed_interleave(fixtures: dict[str, TinyModel]) -> None:
    fx = fixtures["glm4_moe_lite"]
    on = MlaDsaAdapter.cache_spec_for(fx.spec, flash_config(fx, True))
    off = MlaDsaAdapter.cache_spec_for(fx.spec, flash_config(fx, False))
    assert routing(MlaDsaAdapter, MlaDsaAdapter, on, on) == {"rope_k": ("rope_k",), "latent": ("latent",)}
    with pytest.raises(ValueError, match="rope_interleave"):
        routing(MlaDsaAdapter, MlaDsaAdapter, on, off)
    dsa = fixtures["glm_moe_dsa"]
    d = MlaDsaAdapter.cache_spec_for(dsa.spec, dsa.hf_config())
    assert routing("mla_dsa", "mla_dsa", d, d) == dict(MlaDsaAdapter.ROUTES)


def test_variants_and_declarations(fixtures: dict[str, TinyModel]) -> None:
    assert set(VARIANTS) == {"glm4_moe_lite", "glm_moe_dsa"}
    lite, dsa = fixtures["glm4_moe_lite"].hf_config(), fixtures["glm_moe_dsa"].hf_config()
    assert variant(lite).index == "none" and index_layers(lite) == ()
    assert index_layers(dsa) == fixtures["glm_moe_dsa"].expected.slot("index").layers
    assert rope_interleave(dsa) is True and rope_interleave(lite) is True
    from transformers import Qwen3Config

    with pytest.raises(ValueError, match="serves"):
        variant(Qwen3Config(num_hidden_layers=1, hidden_size=16, num_attention_heads=2, num_key_value_heads=1))
    assert MlaDsaAdapter.SLOT_SCHEME and MlaDsaAdapter.kind == "mla_dsa"
    assert set(MlaDsaAdapter.ROUTES) == {"rope_k", "latent", "index"}


def test_absorbed_rotation_follows_the_interleave_rule(fixtures: dict[str, TinyModel]) -> None:
    """``mla_absorb.rotate`` picks the interleaved RoPE exactly when ``rope_interleave`` says so."""
    a = adapter(fixtures, "glm4_moe_lite")
    attn = a.decoder_layers()[0].self_attn
    r = int(attn.qk_rope_head_dim)
    q, k = torch.randn(1, 2, 3, r), torch.randn(1, 1, 3, r)
    cos, sin = a.model.model.rotary_emb(q, torch.arange(3)[None] + 5)
    on = rotate(attn, q, k, cos, sin)
    attn.config.rope_interleave = False
    try:
        off = rotate(attn, q, k, cos, sin)
    finally:
        attn.config.rope_interleave = True
    assert not torch.allclose(on[1], off[1])


# ------------------------------------------------------------------------------------------------- R2 / R3
@pytest.mark.parametrize("name", GLM)
def test_load_stores_the_selfcheck(fixtures: dict[str, TinyModel], name: str) -> None:
    a = adapter(fixtures, name)
    prov = a.rope_provenance
    assert set(prov["slots"]) == {s.name for s in a.cache.slots if s.rope is not None}
    assert prov["position"] >= a.spec.context_max - 8
    rot = model_rotary(fixtures[name].hf_config())
    for s in a.cache.slots:
        if s.rope is None:
            continue
        assert torch.equal(torch.tensor(s.rope.inv_freq), rot.inv_freq)
        got = prov["slots"][s.name]
        assert got["rope"]["rope_interleave"] is True
        assert got["rope"]["inv_freq_sha"] == inv_freq_sha(s.rope)
        assert got["shift_err"] <= BF16_SLOT_TOL and got["round_trip_err"] <= 1e-2


# ------------------------------------------------------------------------------------------------- B2
def _slot_err(a: dict, b: dict) -> float:
    return max(rel(x, y) for name in a for x, y in zip(a[name], b[name], strict=True) if x is not None)


@pytest.mark.parametrize("name", GLM)
def test_shifted_prefill_needs_positions(fixtures: dict[str, TinyModel], name: str) -> None:
    """A prefill at P..P+T-1 (no padding) is marked: ``to_slots`` without positions raises; with them it strips to
    the content of the same tokens at 0..T-1 on every layer (fp32: attention is relative, so only float noise
    remains); a position off by one changes the rope slots."""
    a = adapter(fixtures, name, fp32=True)
    x, P = ids(11, 1)[None], 777
    with torch.no_grad():
        base = a.prefill(x).cache
        assert not is_shifted(base)
        ref = a.to_slots(base)
        pos = torch.arange(P, P + 11)[None]
        shifted = a.prefill(x, position_ids=pos).cache
        assert is_shifted(shifted)
        with pytest.raises(ValueError, match="positions"):
            a.to_slots(shifted)
        got = a.to_slots(shifted, positions=pos)
        assert _slot_err(got, ref) <= FP32_SLOT_TOL
        strided = a.to_slots(shifted, stride=3, positions=pos)
        assert _slot_err(strided, a.to_slots(base, stride=3)) <= FP32_SLOT_TOL
        wrong = a.to_slots(shifted, positions=pos + 1)
        assert rel(wrong["rope_k"][0], ref["rope_k"][0]) > 10 * rel(got["rope_k"][0], ref["rope_k"][0])
        with pytest.raises(ValueError, match="positions must be"):
            a.to_slots(shifted, positions=pos[:, :-1])


def test_padding_marks(fixtures: dict[str, TinyModel]) -> None:
    """Left padding marks the cache; right padding (column = position for every real token) does not; a decode
    step that continues the positions keeps an unmarked cache unmarked."""
    a = adapter(fixtures, "glm_moe_dsa")
    seqs = [ids(9, 2), ids(6, 3)]
    with torch.no_grad():
        right = torch.zeros(2, 9, dtype=torch.long)
        right[0], right[1, :6] = seqs[0], seqs[1]
        rc = a.prefill(right).cache
        assert not is_shifted(rc)
        a.forward(ids(1, 4)[None].expand(2, 1), rc, position_ids=torch.full((2, 1), 9))
        assert not is_shifted(rc)
        left = torch.zeros(2, 9, dtype=torch.long)
        left[0], left[1, 3:] = seqs[0], seqs[1]
        mask = torch.ones(2, 9, dtype=torch.long)
        mask[1, :3] = 0
        lc = a.prefill(left, attention_mask=mask).cache
        assert getattr(lc, SHIFTED_ATTR) is True
        with pytest.raises(ValueError, match="positions"):
            a.to_slots(lc)


def test_from_slots_marks_shifted_positions_and_decode_refuses(fixtures: dict[str, TinyModel]) -> None:
    a = adapter(fixtures, "glm_moe_dsa")
    with torch.no_grad():
        slots = a.to_slots(a.prefill(ids(10, 5)[None]).cache)
        plain = a.from_slots(slots, positions=torch.arange(10), dtype=a.dtype, frozen=False)
        assert not is_shifted(plain)
        moved = a.from_slots(slots, positions=torch.arange(10) + 4, dtype=a.dtype, frozen=False)
        assert is_shifted(moved)
        ds = a.new_decode_state(1, 16)
        ds.insert(0, plain, 10)
        with pytest.raises(ValueError, match="positions 0..length-1"):
            ds.insert(0, moved, 10)
        mask = torch.ones(1, 10, dtype=torch.long)
        mask[0, :2] = 0
        with pytest.raises(ValueError, match="positions 0..length-1"):
            ds.insert(0, a.prefill(ids(10, 6)[None], attention_mask=mask).cache, 10)


def test_load_refuses_a_wrong_convention(fixtures: dict[str, TinyModel]) -> None:
    """A GLM rope slot declared ``interleaved`` (GLM writes half-split on the de-interleaved key) strips wrongly at
    the far position, so the self-check at the end of ``load`` refuses the model."""
    fx = fixtures["glm4_moe_lite"]
    spec = dataclasses.replace(fx.spec, rope={"rope_k": "interleaved", "latent": "none"})
    assert MlaDsaAdapter.cache_spec_for(spec, fx.hf_config()).slot("rope_k").rope.convention == "interleaved"
    with pytest.raises(RopeSelfCheckError, match="rope_k"):
        MlaDsaAdapter.load(spec, CPU)
