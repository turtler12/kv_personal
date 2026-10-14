#!/usr/bin/env python3
"""CPU-only YaRN/RoPE cache-roundtrip evidence for the long-context campaign.

This constructs a random, deliberately tiny Qwen2 model.  It exercises the
installed Transformers RoPE implementation and the production cache-content
helpers without loading a checkpoint, downloading artifacts, or using CUDA.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import torch
import transformers
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "research"))

from router.research.real_kv_transfer.cross_family_multigpu import (  # noqa: E402
    _capture_content_to_device,
    build_cache_from_content,
)
from router.research.real_kv_transfer.cross_family_prefill import rotate_half  # noqa: E402


PINNED_CONFIG_URL = (
    "https://huggingface.co/Qwen/Qwen2.5-72B-Instruct/blob/"
    "1793d8dc84ca3da170f80213bdb82b082f9a65c0/config.json"
)
QWEN_LONG_CONTEXT_URL = "https://huggingface.co/Qwen/Qwen2.5-72B-Instruct#processing-long-texts"
TRANSFORMERS_ROPE_URL = "https://huggingface.co/docs/transformers/internal/rope_utils"
POSITIONS = (0, 8191, 16383, 32767, 49151, 65535)


def tiny_model(*, yarn: bool) -> Qwen2ForCausalLM:
    """Keep head_dim=128 and full RoPE while making CPU validation inexpensive."""

    kwargs: dict[str, Any] = {}
    if yarn:
        kwargs["rope_scaling"] = {
            "type": "yarn",
            "factor": 2.0,
            "original_max_position_embeddings": 32768,
        }
    config = Qwen2Config(
        vocab_size=257,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        # Current Transformers validates factor against this effective context
        # limit and original_max_position_embeddings; 2 * 32768 = 65536.
        max_position_embeddings=65536 if yarn else 32768,
        rope_theta=1_000_000.0,
        use_sliding_window=False,
        **kwargs,
    )
    model = Qwen2ForCausalLM(config).eval()
    if model.config.hidden_size // model.config.num_attention_heads != 128:
        raise AssertionError("tiny model must retain Qwen2.5-72B's head_dim=128")
    return model


def angles(model: Qwen2ForCausalLM, positions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    dummy = torch.zeros(1, positions.shape[-1], 1, dtype=torch.float32)
    return model.model.rotary_emb(dummy, positions[None])


def maximum_abs_error(left: torch.Tensor, right: torch.Tensor) -> float:
    return float((left.float() - right.float()).abs().max().item())


@torch.no_grad()
def run_checks() -> dict[str, Any]:
    torch.manual_seed(20261009)
    yarn_model = tiny_model(yarn=True)
    default_model = tiny_model(yarn=False)
    selected = torch.tensor(POSITIONS, dtype=torch.long)
    cos, sin = angles(yarn_model, selected)

    # Dense construction is deliberately RoPE-only: it never runs a 64K model forward.
    dense_positions = torch.arange(65536, dtype=torch.long)[None]
    dense_dummy = torch.zeros(1, 65536, 1, dtype=torch.float32)
    dense_cos, dense_sin = yarn_model.model.rotary_emb(dense_dummy, dense_positions)
    dense_cos_error = maximum_abs_error(cos, dense_cos[:, selected])
    dense_sin_error = maximum_abs_error(sin, dense_sin[:, selected])
    if dense_cos_error != 0.0 or dense_sin_error != 0.0:
        raise AssertionError("sampled YaRN angles disagree with dense 0..65535 construction")

    scale = float(yarn_model.model.rotary_emb.attention_scaling)
    expected_scale = 1.0 + 0.1 * math.log(2.0)
    if not math.isclose(scale, expected_scale, rel_tol=1e-6, abs_tol=1e-6):
        raise AssertionError(f"unexpected installed YaRN attention scale: {scale}")
    amplitude_error = maximum_abs_error(
        cos.square() + sin.square(), torch.full_like(cos, scale * scale)
    )
    if amplitude_error > 2e-6:
        raise AssertionError("YaRN cosine/sine amplitude does not match attention scaling")

    default_cos, _ = angles(default_model, selected)
    if not torch.allclose(cos[:, :1], torch.full_like(cos[:, :1], scale), atol=2e-6, rtol=0):
        raise AssertionError("YaRN position zero does not preserve the expected amplitude")
    if torch.allclose(cos[:, 1:] / scale, default_cos[:, 1:], atol=1e-5, rtol=1e-5):
        raise AssertionError("YaRN did not alter nonzero position frequencies relative to default RoPE")

    key = torch.randn(1, 1, len(POSITIONS), 128, dtype=torch.float32)
    cache_cos, cache_sin = cos[:, None], sin[:, None]
    rotated = key * cache_cos + rotate_half(key) * cache_sin
    recovered = (rotated * cache_cos - rotate_half(rotated) * cache_sin) / (
        cache_cos.square() + cache_sin.square()
    )
    direct_roundtrip_error = maximum_abs_error(key, recovered)
    if direct_roundtrip_error > 3e-6:
        raise AssertionError(f"YaRN key inverse/forward round trip error: {direct_roundtrip_error}")

    prefix = torch.tensor([[3, 5, 7, 11, 13, 17, 19]], dtype=torch.long)
    suffix = torch.tensor([[23, 29, 31]], dtype=torch.long)
    prefetched = yarn_model(input_ids=prefix, use_cache=True)
    content = _capture_content_to_device(prefetched.past_key_values, yarn_model, torch.device("cpu"))
    rebuilt = build_cache_from_content(content, yarn_model)
    native_again = yarn_model(input_ids=prefix, use_cache=True)
    native_logits = yarn_model(
        input_ids=suffix, past_key_values=native_again.past_key_values, use_cache=True
    ).logits
    rebuilt_logits = yarn_model(input_ids=suffix, past_key_values=rebuilt, use_cache=True).logits
    cache_logit_error = maximum_abs_error(native_logits, rebuilt_logits)
    if cache_logit_error > 2e-5:
        raise AssertionError(f"native/rebuilt suffix logits differ: {cache_logit_error}")

    return {
        "status": "pass",
        "runtime": {"torch": torch.__version__, "transformers": transformers.__version__, "device": "cpu"},
        "tiny_geometry": {"layers": 2, "hidden_size": 256, "q_heads": 2, "kv_heads": 1, "head_dim": 128},
        "yarn": {"factor": 2.0, "original_max_position_embeddings": 32768, "max_position_embeddings": 65536, "tested_max_position": 65535, "attention_scaling": scale},
        "checks": {
            "dense_selected_cos_max_abs_error": dense_cos_error,
            "dense_selected_sin_max_abs_error": dense_sin_error,
            "amplitude_max_abs_error": amplitude_error,
            "direct_key_roundtrip_max_abs_error": direct_roundtrip_error,
            "native_rebuilt_suffix_logits_max_abs_error": cache_logit_error,
        },
        "sources": [PINNED_CONFIG_URL, QWEN_LONG_CONTEXT_URL, TRANSFORMERS_ROPE_URL],
        "limitations": [
            "Random tiny CPU geometry validates RoPE/cache reconstruction mechanics only.",
            "It does not establish Qwen2.5-72B long-context accuracy, capacity, training quality, or mapper generalization.",
            "No model checkpoint, remote artifact, GPU, or 64K model forward was used.",
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="Optional JSON report path; no file is written without it.")
    args = parser.parse_args()
    report = run_checks()
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
