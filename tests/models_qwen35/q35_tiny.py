"""Tiny random Qwen3.5 hybrids (``Qwen3_5ForCausalLM`` of a small ``Qwen3_5TextConfig``) bound to Qwen35Adapter, for
fast tests without checkpoints. Blocks of (L, L, L, F) like the real models; 2 key heads / 4 value heads on the
DeltaNet layers (the 4B's head repeat), partial RoPE 0.25 of a 32-dim attention head.

flash-linear-attention's kernels are Triton (GPU only) and transformers dispatches the gated delta rule to them
whenever the package is installed, so these models run on CUDA when it is available and on the CPU (the torch
reference kernels) only where fla is not installed."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from kvt.config.schema import ModelSpec
from kvt.models.base import Placement
from kvt.models.qwen3_5 import Qwen35Adapter
from tests.fakes.fake_adapter import QWEN3_SAMPLING
from tests.fixtures.tiny_models import _write_tokenizer

SPECIALS = ("<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>")
ROPE = {"k": "half", "v": "none", "q_pre": "none", "k_pre": "none", "v_pre": "none", "a": "none", "b": "none",
        "h": "none"}


def device() -> str:
    if torch.cuda.is_available():
        return "cuda:0"
    if importlib.util.find_spec("fla") is not None:
        pytest.skip("flash-linear-attention is installed (Triton kernels) but there is no GPU")
    return "cpu"


def tiny_adapter(root: Path, *, blocks: int = 2, hidden: int = 64, seed: int = 0,
                 dtype: torch.dtype = torch.float32, name: str = "tiny-qwen3_5",
                 meta_rotary: bool = False) -> Qwen35Adapter:
    """A random tiny Qwen3.5 of ``blocks`` (L, L, L, F) blocks on :func:`device` (weights bf16-representable)."""
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    n = 4 * blocks
    cfg = Qwen3_5TextConfig(
        vocab_size=97, hidden_size=hidden, intermediate_size=2 * hidden, num_hidden_layers=n,
        num_attention_heads=4, num_key_value_heads=2, head_dim=32, linear_num_key_heads=2,
        linear_num_value_heads=4, linear_key_head_dim=16, linear_value_head_dim=16, linear_conv_kernel_dim=4,
        layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"] * blocks,
        max_position_embeddings=256, initializer_range=0.1, tie_word_embeddings=True, pad_token_id=0,
        eos_token_id=2, bos_token_id=None,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                         "mrope_section": [1, 1, 2], "mrope_interleaved": True})
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        model = Qwen3_5ForCausalLM(cfg)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(p.to(torch.bfloat16).float())
    dev = device()
    model = model.to(device=dev, dtype=dtype)
    if meta_rotary:
        rot = model.model.rotary_emb
        rot.inv_freq = torch.empty_like(rot.inv_freq, device="meta")
        rot.original_inv_freq = torch.empty_like(rot.original_inv_freq, device="meta")
    path = root / name
    path.mkdir(parents=True, exist_ok=True)
    _write_tokenizer(SimpleNamespace(specials=SPECIALS, pad=0, eos=(2,), bos=None), path)
    spec = ModelSpec(
        name=name, hf_id=str(path), revision="0" * 40, adapter="qwen3_5", adapter_options={}, tokenizer_id=str(path),
        tokenizer_revision="0" * 40, chat="qwen3_5", chat_options={}, thinking="toggle", seq_prefix=(),
        weights="bf16", fp8_bwd_dtype=None, rope=ROPE,
        geometry={"layers": n, "attention_layers": blocks, "kv_heads": 2, "head_dim": 32, "linear_k_heads": 2,
                  "linear_v_heads": 4, "linear_k_dim": 16, "linear_v_dim": 16},
        context_max=256, hf_cache="shm", sampling=QWEN3_SAMPLING, weight_gb=0.01, prefill_chunk=None)
    return Qwen35Adapter.from_model(spec, model, {"": dev}, Placement((dev,)))
