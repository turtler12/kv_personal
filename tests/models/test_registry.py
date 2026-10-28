"""kvt.models.registry + configs/models/*.toml: all 14 model files load, the 12 old ones' pins / geometry / tokenizer
sources / GPU counts equal the old registry (tests/golden/P1-models/pins.json), the two Qwen3.5 hybrids (new, no old
entry) carry their own pins, the adapter table imports lazily, and each declared geometry matches the pinned
config.json (when cached locally)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from kvt.config.load import load_models
from kvt.config.schema import SpeedConfig
from kvt.models import chat, registry
from kvt.models.base import ModelAdapter

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "P1-models"
PINS = json.loads((GOLDEN / "pins.json").read_text())
OLD_NAME = {"qwen3-0.6b": "0.6B", "qwen3-1.7b": "1.7B", "qwen3-4b": "4B", "qwen3-8b": "8B", "qwen3-14b": "14B",
            "qwen3-32b": "32B", "ministral-3b": "ministral-3B",
            "mistral-128b": "mistral-128B", "glm4.7-flash": "glm4.7-flash", "glm5.3": "glm5.3"}
QWEN35 = {"qwen3.5-0.8b": ("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17", 24),
          "qwen3.5-2b": ("Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc", 24),
          "qwen3.5-4b": ("Qwen/Qwen3.5-4B", "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a", 32),
          "qwen3.5-9b": ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a", 32),
          "qwen3.5-27b": ("Qwen/Qwen3.5-27B", "fc05daec18b0a78c049392ed2e771dde82bdf654", 64)}
QWEN38 = {"qwen3.8-27b": ("Qwen/Qwen3.8-27B", "1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0", 64)}   # qwen3_5 adapter
SLOTS = {"gqa": {"k", "v"}, "mla_dsa": {"rope_k", "latent"},
         "qwen3_5": {"k", "v", "q_pre", "k_pre", "v_pre", "a", "b", "h"},
         "gemma4": {"k_sw", "v_sw", "k_g", "h"},
         "dsv4": {"swa", "csa", "csa_index", "hca", "csa_state", "idx_state", "hca_state"}, "gemma4_kv": {"k_sw", "v_sw", "k_g", "v_g", "k_src", "v_src"}}
DSV4 = {"deepseek-v4-flash": ("deepseek-ai/DeepSeek-V4-Flash", "60d8d70770c6776ff598c94bb586a859a38244f1", 43),
        "deepseek-v4-pro": ("deepseek-ai/DeepSeek-V4-Pro", "b5968e9190ef611bbf34a7229255be88a0e937c1", 61)}
GEMMA4 = {"gemma-4-e2b": ("google/gemma-4-E2B-it", "3e22461f65e89153144f8adb70e3b8c2cc9845a7", 35, "gemma4_kv"),
          "gemma-4-31b": ("google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475", 60, "gemma4"),
          "gemma-4-e4b": ("google/gemma-4-E4B-it", "ee0ef6023621cff504d758262d4e04895a5af4a2", 42, "gemma4_kv")}


@pytest.fixture(scope="module")
def specs():
    return load_models()


def test_all_load(specs) -> None:
    assert sorted(specs) == sorted([*OLD_NAME, *QWEN35, *QWEN38, *GEMMA4, *DSV4])
    for name, s in specs.items():
        assert s.name == name
        chat.for_spec(s)   # the chat format and its options resolve


def test_pins_equal_old_registry(specs) -> None:
    old = PINS["registry"]
    assert sorted(OLD_NAME.values()) == sorted(old)
    for name in OLD_NAME:
        s = specs[name]
        o = old[OLD_NAME[name]]
        assert (s.hf_id, s.revision) == (o["model_id"], o["revision"]), name
        assert s.geometry["layers"] == o["layers"], name
        if s.adapter == "gqa":
            assert (s.geometry["kv_heads"], s.geometry["head_dim"]) == (o["kv_heads"], o["head_dim"]), name


def test_tokenizer_sources(specs) -> None:
    mistral_tok = tuple(PINS["mistral_tokenizer_repo"])
    glm_tok = PINS["registry"][PINS["glm5_tokenizer_name"]]
    for name in OLD_NAME:
        s = specs[name]
        tok = (s.tokenizer_id, s.tokenizer_revision)
        if PINS["custom_loaders"].get(OLD_NAME[name]) == "mistral3":
            assert tok == mistral_tok, name
        elif PINS["custom_loaders"].get(OLD_NAME[name]) == "glm5":
            assert tok == (glm_tok["model_id"], glm_tok["revision"]), name
        else:
            assert tok == (s.hf_id, s.revision), name


def test_family_properties(specs) -> None:
    for name, s in specs.items():
        slots = SLOTS[s.adapter] | ({"index"} if name == "glm5.3" else set()) | (
            {"swa_main"} if name == "deepseek-v4-flash" else set())
        assert set(s.rope) == slots, name
        assert s.rope.get("v", "none") == "none" and s.rope.get("latent", "none") == "none"
        fam = name.split("-")[0].split(".")[0]
        if name in DSV4:
            assert (s.hf_id, s.revision, s.geometry["layers"], s.adapter, s.chat) == (*DSV4[name], "dsv4", "dsv4")
            assert (s.tokenizer_id, s.tokenizer_revision) == DSV4["deepseek-v4-pro"][:2]   # one tokenizer
            assert (s.thinking, s.seq_prefix, s.weights) == ("toggle", ("<｜begin▁of▁sentence｜>",), "fp8_native")
        elif name in GEMMA4:
            assert (s.hf_id, s.revision, s.geometry["layers"], s.adapter) == GEMMA4[name]
            assert (s.thinking, s.seq_prefix, s.rope["k_sw"], s.rope["k_g"]) == ("toggle", ("<bos>",), "half", "half")
        elif name in QWEN35 or name in QWEN38:
            want = "qwen3_8" if name in QWEN38 else "qwen3_5"
            assert (s.chat, s.thinking, s.seq_prefix, s.rope["k"], s.adapter) == (want, "toggle", (), "half",
                                                                                  "qwen3_5")
            assert (s.hf_id, s.revision, s.geometry["layers"]) == {**QWEN35, **QWEN38}[name]
            assert (s.tokenizer_id, s.tokenizer_revision) == (s.hf_id, s.revision) and s.prefill_chunk is None
        elif fam == "qwen3":
            assert (s.chat, s.thinking, s.seq_prefix, s.rope["k"]) == ("qwen3", "toggle", (), "half")
        elif fam in ("ministral", "mistral"):
            assert (s.chat, s.thinking, s.seq_prefix, s.rope["k"]) == ("mistral3", "never", ("<s>",), "half")
            assert s.skip_modules == tuple(PINS["mistral_skip"])
            assert all(list(p) in PINS["mistral_prefixes"] for p in s.weight_key_remap.items())
        else:
            assert s.seq_prefix == ("[gMASK]", "<sop>") and s.thinking == "always" and s.prefill_chunk == 2048
            assert s.rope["rope_k"] == "half"
    assert specs["glm5.3"].chat_options == {"effort": "max"} and specs["glm5.3"].weights == "fp8_native"
    assert specs["glm5.3"].fp8_bwd_dtype == "bf16" and specs["mistral-128b"].weights == "fp8_dequant"
    assert specs["qwen3.8-27b"].chat_options == {"reasoning_effort": "xhigh"}
    assert len({str(s.identity()) for s in specs.values()}) == len(specs) == 21   # 18 - the 2 removed models (2026-10-23) + the 3 Gemma-4 + the 2 DeepSeek-V4 models


def test_adapter_table_lazy() -> None:
    assert set(registry.ADAPTERS) == {"gqa", "mla_dsa", "qwen3_5", "gemma4", "gemma4_kv", "dsv4"}
    for kind in registry.ADAPTERS:
        cls = registry.adapter_class(kind)
        assert issubclass(cls, ModelAdapter) and cls.kind == kind
    with pytest.raises(KeyError):
        registry.adapter_class("ssm")  # type: ignore[arg-type]


def test_prefill_chunk_resolution(specs) -> None:
    assert registry.resolve_prefill_chunk(specs["glm5.3"], SpeedConfig()) == 2048
    assert registry.resolve_prefill_chunk(specs["qwen3-8b"], SpeedConfig()) is None
    assert registry.resolve_prefill_chunk(specs["qwen3-8b"], SpeedConfig(prefill_chunk=512)) == 512


def test_geometry_matches_pinned_configs(specs) -> None:
    from huggingface_hub import constants

    checked = 0
    for name, s in specs.items():
        try:
            cfg = registry.hf_config(s, cache_dir=constants.HF_HUB_CACHE, local_files_only=True).get_text_config()
        except Exception:  # noqa: BLE001
            continue
        g = s.geometry
        assert cfg.num_hidden_layers == g["layers"], name
        if s.adapter == "gqa":
            head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
            assert (cfg.num_key_value_heads, head_dim) == (g["kv_heads"], g["head_dim"]), name
        elif s.adapter in ("gemma4", "gemma4_kv"):
            from kvt.models.gemma4 import geometry, layout

            assert dict(g) == geometry(layout(cfg)), name
        elif s.adapter == "dsv4":
            from kvt.models.dsv4 import geometry, layout

            assert dict(g) == geometry(layout(cfg)), name
        elif s.adapter == "qwen3_5":
            assert dict(g) == {"layers": cfg.num_hidden_layers, "attention_layers": cfg.layer_types.count(
                "full_attention"), "kv_heads": cfg.num_key_value_heads, "head_dim": cfg.head_dim,
                "linear_k_heads": cfg.linear_num_key_heads, "linear_v_heads": cfg.linear_num_value_heads,
                "linear_k_dim": cfg.linear_key_head_dim, "linear_v_dim": cfg.linear_value_head_dim}, name
        else:
            assert (cfg.kv_lora_rank, cfg.qk_rope_head_dim) == (g["latent"], g["rope_k"]), name
            if "index" in g:
                full = sum(1 for t in cfg.indexer_types if t == "full")
                assert (cfg.index_head_dim, full) == (g["index"], g["index_layers"]), name
        checked += 1
    if not checked:
        pytest.skip("no pinned config.json in the local HF cache")


def test_tokenizer_fingerprint() -> None:
    """Equal for two repos that pin one tokenizer (Qwen3 1.7B / 8B; Mistral 3B / 128B pin the same files), different
    across families (skips without the local tokenizer files)."""
    from tests.models.test_chat import _tok

    toks = {m: _tok(m) for m in ("qwen3-1.7b", "qwen3-8b", "glm5.3", "mistral-128b")}
    if any(t is None for t in toks.values()):
        pytest.skip("tokenizer files not in the local HF cache")
    fp = {m: registry.tokenizer_fingerprint(t) for m, t in toks.items()}
    assert fp["qwen3-1.7b"] == fp["qwen3-8b"]
    assert len({fp["qwen3-8b"], fp["glm5.3"], fp["mistral-128b"]}) == 3
    assert all(len(v) == 16 for v in fp.values())
