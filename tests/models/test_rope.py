"""kvt.models.rope: RotaryCodec vs goldens from the old ``QwenRotaryAdapter`` (tests/golden/P1-models/capture_old.py),
round trips per convention, and the codec vs transformers 5.x's own rotary modules / key rotations on tiny configs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file

from kvt.models.base import RopeSpec
from kvt.models.rope import RopeConfigError, RotaryCodec, describe, inv_freq, inv_freq_sha, rope_spec

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "P1-models"


def _golden(group: str) -> tuple[dict[str, torch.Tensor], dict[str, dict]]:
    meta = json.loads((GOLDEN / f"rope_{group}.json").read_text())
    meta.pop("_env")
    return load_file(str(GOLDEN / f"rope_{group}.safetensors")), meta


def _spec(m: dict) -> RopeSpec:
    """The golden slot's RopeSpec: default RoPE as a synthetic spec; yarn (Mistral) through ``rope_spec`` on a tiny
    Ministral3 config holding the golden rope parameters (frequencies from the model's own rotary class)."""
    if m["scaling"] is None:
        return RopeSpec(convention=m["convention"], rotary_dim=m["rotary_dim"], theta=m["theta"], scaling=None)
    from transformers import Ministral3Config

    params = dict(m["scaling"])
    max_pos = int(params.pop("max_position_embeddings", 262144))   # the real Mistral window (yarn uses factor)
    cfg = Ministral3Config(hidden_size=m["head_dim"], num_attention_heads=1, num_key_value_heads=1,
                           head_dim=m["head_dim"], max_position_embeddings=max_pos,
                           rope_parameters={**params, "rope_theta": m["theta"]})
    spec = rope_spec(m["convention"], cfg, rotary_dim=m["rotary_dim"])
    assert spec.attention_scaling == pytest.approx(m["attention_scaling"], abs=1e-12)
    return spec


def _yarn_spec(conv: str, rotary_dim: int) -> RopeSpec:
    from transformers import Ministral3Config

    cfg = Ministral3Config(hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=rotary_dim,
                           max_position_embeddings=262144, rope_parameters={
                               "rope_type": "yarn", "rope_theta": 1e6, "factor": 64.0,
                               "original_max_position_embeddings": 4096, "beta_fast": 4.0, "beta_slow": 1.0,
                               "mscale": 1.0, "mscale_all_dim": 0.0, "llama_4_scaling_beta": 0.0})
    return rope_spec(conv, cfg)


CASES = [(g, k) for g in ("tf4", "tf5") for k in sorted(json.loads((GOLDEN / f"rope_{g}.json").read_text()))
         if not k.startswith("_")]


@pytest.mark.parametrize(("group", "slot"), CASES)
def test_matches_old_adapter_bitwise(group: str, slot: str) -> None:
    """strip / apply equal the old QwenRotaryAdapter bit for bit (fp32 and bf16 keys, [T] and [B, T] positions)."""
    tensors, meta = _golden(group)
    codec = RotaryCodec(_spec(meta[slot]), meta[slot]["head_dim"])
    n = 0
    for key in sorted(k[: -len(".x")] for k in tensors if k.startswith(slot + ".") and k.endswith(".x")):
        x, pos = tensors[f"{key}.x"], tensors[f"{key}.pos"]
        for op in ("strip", "apply"):
            got = getattr(codec, op)(x, pos)
            assert got.dtype == x.dtype
            assert torch.equal(got, tensors[f"{key}.{op}"]), f"{key} {op}"
        n += 1
    assert n == 4


@pytest.mark.parametrize("conv", ["half", "interleaved"])
@pytest.mark.parametrize(("rotary_dim", "yarn", "s"), [
    (16, False, 1.0),
    (8, False, 1.0),   # partial: the last 8 dims pass through
    (16, True, 1.4158883083359672),
])
def test_round_trip(conv: str, rotary_dim: int, yarn: bool, s: float) -> None:
    spec = _yarn_spec(conv, rotary_dim) if yarn else RopeSpec(convention=conv, rotary_dim=rotary_dim, theta=1e6,
                                                               scaling=None)
    assert spec.attention_scaling == pytest.approx(s, abs=1e-12)
    codec = RotaryCodec(spec, 16)
    x = torch.randn(2, 3, 5, 16, dtype=torch.float64).float()
    pos = torch.tensor([[0, 1, 2, 3, 4], [40000, 40001, 40002, 40003, 40004]])
    y = codec.apply(x, pos)
    torch.testing.assert_close(codec.strip(y, pos), x, rtol=1e-5, atol=1e-5)
    if rotary_dim < 16:
        assert torch.equal(y[..., rotary_dim:], x[..., rotary_dim:])
    # a rotation scales norms by s exactly (per pair)
    torch.testing.assert_close(y[..., :rotary_dim].norm(dim=-1), s * x[..., :rotary_dim].norm(dim=-1), rtol=1e-5,
                               atol=1e-5)
    # bf16 round trip: float noise only
    xb = x.bfloat16()
    torch.testing.assert_close(codec.strip(codec.apply(xb, pos), pos).float(), xb.float(), rtol=0.05, atol=0.05)


def test_slot_layout_equals_head_layout() -> None:
    codec = RotaryCodec(RopeSpec("half", 16, 1e6, None), 16)
    x = torch.randn(2, 5, 3 * 16)   # [B, T, heads * head_dim], head-major
    pos = torch.arange(5)
    heads = x.reshape(2, 5, 3, 16).transpose(1, 2)
    want = codec.strip(heads, pos).transpose(1, 2).reshape(2, 5, 48)
    assert torch.equal(codec.strip_slot(x, pos), want)
    torch.testing.assert_close(codec.apply_slot(codec.strip_slot(x, pos), pos), x, rtol=1e-5, atol=1e-5)


def test_inconsistent_specs_refused() -> None:
    """A non-default spec without the module's frequencies, a default spec with a scaling factor, a rotary width
    that is not 2 * len(inv_freq), and rotary_dim > head_dim are refused (never recomputed from theta)."""
    yarn = {"rope_type": "yarn", "factor": 64.0, "original_max_position_embeddings": 4096, "beta_fast": 4.0,
            "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 0.0}
    with pytest.raises(ValueError, match="inv_freq"):
        RotaryCodec(RopeSpec("half", 16, 1e6, yarn, attention_scaling=1.0), 16)
    with pytest.raises(ValueError, match="attention_scaling"):
        RotaryCodec(RopeSpec("half", 16, 1e6, None, attention_scaling=1.4), 16)
    with pytest.raises(ValueError, match="2 \\* len"):
        RotaryCodec(RopeSpec("half", 16, 1e6, None, inv_freq=(1.0,) * 4), 16)
    with pytest.raises(ValueError):
        RotaryCodec(RopeSpec("half", 32, 1e6, None), 16)


# ------------------------------------------------------------------------------------------------- vs tf5 models
def _cos_sin(rot, n: int, dtype: torch.dtype):
    pos = torch.tensor([list(range(n)), list(range(30000, 30000 + n))])
    cos, sin = rot(torch.zeros(1, 1, dtype=dtype), pos)
    return pos, cos, sin


def test_qwen3_matches_tf5_rotation() -> None:
    from transformers import Qwen3Config
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding, apply_rotary_pos_emb

    cfg = Qwen3Config(hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16, rope_theta=1e6)
    rot = Qwen3RotaryEmbedding(cfg)
    spec = rope_spec("half", cfg, rotary_dim=16)
    codec = RotaryCodec(spec, 16)
    assert torch.equal(codec.inv_freq, rot.inv_freq)
    pos, cos, sin = _cos_sin(rot, 7, torch.bfloat16)
    k = torch.randn(2, 2, 7, 16).bfloat16()
    _, k_rot = apply_rotary_pos_emb(k, k, cos, sin)
    assert torch.equal(codec.apply(k, pos), k_rot)


def test_ministral3_yarn_matches_tf5_rotation() -> None:
    from transformers import Ministral3Config
    from transformers.models.ministral3.modeling_ministral3 import Ministral3RotaryEmbedding, apply_rotary_pos_emb

    rp = {"rope_type": "yarn", "rope_theta": 1e6, "factor": 64.0, "original_max_position_embeddings": 4096,
          "beta_fast": 4.0, "beta_slow": 1.0, "mscale": 1.0, "mscale_all_dim": 0.0, "llama_4_scaling_beta": 0.0}
    cfg = Ministral3Config(hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                           max_position_embeddings=262144, rope_parameters=rp)
    rot = Ministral3RotaryEmbedding(cfg)
    spec = rope_spec("half", cfg, rotary_dim=16)
    assert spec.attention_scaling == pytest.approx(1.4158883083359672, abs=1e-12)
    assert spec.attention_scaling == rot.attention_scaling
    codec = RotaryCodec(spec, 16)
    assert torch.equal(codec.inv_freq, rot.inv_freq)
    for dt in (torch.float32, torch.bfloat16):
        pos, cos, sin = _cos_sin(rot, 7, dt)
        k = torch.randn(2, 2, 7, 16).to(dt)
        _, k_rot = apply_rotary_pos_emb(k, k, cos, sin)
        assert torch.equal(codec.apply(k, pos), k_rot)


def test_ernie_interleaved_matches_tf5_rotation() -> None:
    from transformers import Ernie4_5Config
    from transformers.models.ernie4_5.modeling_ernie4_5 import Ernie4_5RotaryEmbedding, apply_rotary_pos_emb

    cfg = Ernie4_5Config(hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                         rope_parameters={"rope_type": "default", "rope_theta": 5e5})
    rot = Ernie4_5RotaryEmbedding(cfg)
    codec = RotaryCodec(rope_spec("interleaved", cfg, rotary_dim=16), 16)
    assert torch.equal(codec.inv_freq, rot.inv_freq)
    pos, cos, sin = _cos_sin(rot, 7, torch.bfloat16)
    k = torch.randn(2, 2, 7, 16).bfloat16()
    _, k_rot = apply_rotary_pos_emb(k, k, cos, sin)
    assert torch.equal(codec.apply(k, pos), k_rot)


def test_glm_deinterleaved_write_is_half_split() -> None:
    """GLM (glm5_map.py:5-9): the model's interleaved rotation of k equals the half-split rotation of the
    de-interleaved content cat(k_even, k_odd), so ``half`` strips / re-applies the rope key and the partial indexer key
    exactly; GLM-5.3's rotary angles come from its config (rotary dim = qk_rope_head_dim)."""
    from transformers import GlmMoeDsaConfig
    from transformers.models.glm_moe_dsa.modeling_glm_moe_dsa import (
        GlmMoeDsaRotaryEmbedding,
        apply_rotary_pos_emb_interleave,
    )

    cfg = GlmMoeDsaConfig(hidden_size=64, num_attention_heads=4, num_key_value_heads=4, qk_rope_head_dim=16,
                          qk_nope_head_dim=16, v_head_dim=16, kv_lora_rank=32, q_lora_rank=32, index_head_dim=32,
                          rope_parameters={"rope_type": "default", "rope_theta": 8e6})
    rot = GlmMoeDsaRotaryEmbedding(cfg)
    rope_k = RotaryCodec(rope_spec("half", cfg, rotary_dim=16), 16)
    index = RotaryCodec(rope_spec("half", cfg, rotary_dim=16), 32)
    assert torch.equal(rope_k.inv_freq, rot.inv_freq)
    for dt in (torch.float32, torch.bfloat16):
        pos, cos, sin = _cos_sin(rot, 7, dt)
        k = torch.randn(2, 1, 7, 16).to(dt)
        _, k_rot = apply_rotary_pos_emb_interleave(k, k, cos, sin)
        content = torch.cat([k[..., 0::2], k[..., 1::2]], dim=-1)
        assert torch.equal(rope_k.apply(content, pos), k_rot)
        if dt == torch.float32:
            torch.testing.assert_close(rope_k.strip(k_rot, pos), content, rtol=1e-5, atol=1e-5)
        # indexer key: RoPE on the first rope dims (interleaved write), the rest passes through
        ix = torch.randn(2, 1, 7, 32).to(dt)
        _, ix_rot = apply_rotary_pos_emb_interleave(ix[..., :16], ix[..., :16], cos, sin)
        ix_content = torch.cat([ix[..., 0:16:2], ix[..., 1:16:2], ix[..., 16:]], dim=-1)
        assert torch.equal(index.apply(ix_content, pos), torch.cat([ix_rot, ix[..., 16:]], dim=-1))


def test_default_inv_freq_formula() -> None:
    freq, s = inv_freq(RopeSpec("half", 8, 1e6, None))
    assert s == 1.0 and freq.dtype == torch.float32
    assert torch.equal(freq, 1.0 / (1e6 ** (torch.arange(0, 8, 2, dtype=torch.int64).float() / 8)))


def test_rope_spec_from_real_configs() -> None:
    """``rope_spec`` on the pinned tf5 configs reproduces the golden RopeSpecs (skips without the config files)."""
    from huggingface_hub import hf_hub_download
    from transformers import AutoConfig

    from kvt.models import registry

    _, meta4 = _golden("tf4")
    _, meta5 = _golden("tf5")
    meta = {**meta4, **meta5}
    specs = registry.model_specs()
    checked = 0
    for key, m in meta.items():
        name, slot = key.rsplit(".", 1)
        s = specs[name]
        try:
            path = hf_hub_download(s.hf_id, "config.json", revision=s.revision, local_files_only=True)
        except Exception:  # noqa: BLE001
            continue
        cfg = AutoConfig.from_pretrained(str(Path(path).parent)).get_text_config()
        assert s.rope[slot] == m["convention"]
        got = rope_spec(s.rope[slot], cfg, rotary_dim=m["rotary_dim"])
        assert (got.theta, got.rotary_dim) == (m["theta"], m["rotary_dim"]), key
        assert got.attention_scaling == pytest.approx(m["attention_scaling"], abs=1e-12), key
        if m["scaling"] is not None:
            for k, v in m["scaling"].items():
                assert got.scaling[k] == v, (key, k)
        else:
            assert got.scaling is None, key
        checked += 1
    if not checked:
        pytest.skip("pinned config.json files not in the local HF cache")


# ------------------------------------------------------------------------------------------------- R1 / R2 / R4
def _qwen3(rope_parameters: dict, **kw: object):
    from transformers import Qwen3Config

    return Qwen3Config(hidden_size=64, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
                       max_position_embeddings=32, rope_parameters=rope_parameters, **kw)


STATIC = {
    "linear": {"rope_type": "linear", "rope_theta": 1e4, "factor": 2.0},
    "llama3": {"rope_type": "llama3", "rope_theta": 1e4, "factor": 8.0, "low_freq_factor": 1.0,
               "high_freq_factor": 4.0, "original_max_position_embeddings": 8},
    "yarn": {"rope_type": "yarn", "rope_theta": 1e4, "factor": 4.0, "original_max_position_embeddings": 8},
    "proportional": {"rope_type": "proportional", "rope_theta": 1e4},
    "proportional-partial": {"rope_type": "proportional", "rope_theta": 1e4, "partial_rotary_factor": 0.5},
}


@pytest.mark.parametrize("name", sorted(STATIC))
def test_static_rope_types_take_the_module_frequencies(name: str) -> None:
    """R1 allowlist + R2: every static type is accepted, and the spec carries the rotary module's own inv_freq and
    attention_scaling (rotary_dim = 2 * len(inv_freq)); the codec then reproduces HF's key rotation, including
    proportional + partial_rotary_factor, whose zero-frequency tail pairs pass through."""
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding, apply_rotary_pos_emb

    cfg = _qwen3(dict(STATIC[name]))
    rot = Qwen3RotaryEmbedding(cfg)
    spec = rope_spec("half", cfg)
    assert spec.rotary_dim == 2 * rot.inv_freq.numel() and spec.attention_scaling == rot.attention_scaling
    codec = RotaryCodec(spec, 16)
    assert torch.equal(codec.inv_freq, rot.inv_freq)
    pos, cos, sin = _cos_sin(rot, 7, torch.float32)
    k = torch.randn(2, 2, 7, 16)
    _, k_rot = apply_rotary_pos_emb(k, k, cos, sin)
    assert torch.equal(codec.apply(k, pos), k_rot)
    torch.testing.assert_close(codec.strip(k_rot, pos), k, rtol=1e-5, atol=1e-5)
    with pytest.raises(RopeConfigError, match="rotary_dim"):   # an adapter expecting another width is refused
        rope_spec("half", cfg, rotary_dim=spec.rotary_dim - 2)


def test_length_dependent_rope_types_refused() -> None:
    """R1: dynamic NTK and longrope change their frequencies with the sequence length: refused with the reason."""
    from transformers import LlamaConfig, Phi3Config

    dyn = LlamaConfig(hidden_size=64, num_attention_heads=4, max_position_embeddings=32,
                      rope_parameters={"rope_type": "dynamic", "rope_theta": 1e4, "factor": 2.0})
    with pytest.raises(RopeConfigError, match="'dynamic' is not static"):
        rope_spec("half", dyn)
    long = Phi3Config(hidden_size=64, num_attention_heads=4, max_position_embeddings=32,
                      original_max_position_embeddings=16,
                      rope_parameters={"rope_type": "longrope", "rope_theta": 1e4, "short_factor": [1.0] * 8,
                                       "long_factor": [2.0] * 8, "original_max_position_embeddings": 16})
    with pytest.raises(RopeConfigError, match="'longrope' is not static"):
        rope_spec("half", long)


def test_unrepresentable_rope_configs_refused() -> None:
    """R4: per-layer-type rope parameters, mrope, per-layer NoPE and unknown keys are refused explicitly."""
    from transformers import Gemma3TextConfig, Qwen2VLTextConfig, SmolLM3Config

    cases = {
        "per-layer-type": Gemma3TextConfig(hidden_size=64, num_attention_heads=4, head_dim=16),
        "mrope": Qwen2VLTextConfig(hidden_size=64, num_attention_heads=4,
                                   rope_parameters={"rope_type": "default", "rope_theta": 1e4,
                                                    "mrope_section": [2, 3, 3]}),
        "no_rope_layers": SmolLM3Config(hidden_size=64, num_attention_heads=4),
        "unknown rope_parameters": _qwen3({"rope_type": "default", "rope_theta": 1e4, "weird": 1}),
    }
    for what, cfg in cases.items():
        with pytest.raises(RopeConfigError, match=what.split()[0]):
            rope_spec("half", cfg)


def test_rope_interleave_and_provenance() -> None:
    """R5: ``rope_interleave`` is carried by the spec (the adapter passes it); describe() hashes the frequencies."""
    cfg = _qwen3({"rope_type": "default", "rope_theta": 1e6})
    a, b = rope_spec("half", cfg), rope_spec("half", cfg, rope_interleave=True)
    assert not a.rope_interleave and b.rope_interleave and a != b
    d = describe(a)
    assert d["inv_freq_sha"] == inv_freq_sha(a) and len(d["inv_freq_sha"]) == 12 and "inv_freq" not in d
    synthetic = RopeSpec("half", 16, 1e6, None)
    assert inv_freq_sha(synthetic) == inv_freq_sha(a)   # the closed form IS the default module's frequencies
