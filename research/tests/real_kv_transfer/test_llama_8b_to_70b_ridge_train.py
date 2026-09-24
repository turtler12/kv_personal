from __future__ import annotations

import argparse

import pytest
import torch

from research.router.research.real_kv_transfer.llama_8b_to_70b_ridge_train import (
    build_parser,
    fixed_length_token_chunks,
    normalized_depth_layer_scores,
    parse_max_memory,
    rotary_device,
    source_loader_kwargs,
    stack_captures,
)
from research.router.research.real_kv_transfer.layer_selection import (
    select_top_k_source_layers,
)


def test_fixed_length_chunks_are_deterministic_and_strided() -> None:
    tokens = list(range(20))
    assert fixed_length_token_chunks(
        tokens, sequences=3, sequence_length=5, stride=3
    ) == (
        (0, 1, 2, 3, 4),
        (3, 4, 5, 6, 7),
        (6, 7, 8, 9, 10),
    )
    with pytest.raises(ValueError, match="need at least"):
        fixed_length_token_chunks(tokens, sequences=4, sequence_length=8, stride=5)


def test_normalized_scores_rank_nearest_depth_without_all_pair_fitting() -> None:
    scores = normalized_depth_layer_scores(3, 5)
    assert len(scores) == 15
    assert select_top_k_source_layers(scores, target_layer=0, k=1) == (0,)
    assert select_top_k_source_layers(scores, target_layer=2, k=1) == (1,)
    assert select_top_k_source_layers(scores, target_layer=4, k=1) == (2,)
    assert select_top_k_source_layers(scores, target_layer=1, k=2) == (0, 1)


def test_stack_captures_builds_layer_batch_head_sequence_dim_layout() -> None:
    captures = []
    for sample in range(2):
        layers = []
        for layer in range(3):
            key = torch.full((1, 2, 4, 5), sample * 10 + layer, dtype=torch.bfloat16)
            value = key + 100
            layers.append((key, value))
        captures.append(tuple(layers))
    keys, values = stack_captures(captures)
    assert keys.shape == (3, 2, 2, 4, 5)
    assert values.shape == keys.shape
    assert keys[2, 1, 0, 0, 0].item() == 12
    assert values[0, 0, 0, 0, 0].item() == 100


def test_max_memory_parser_normalizes_gpu_keys() -> None:
    assert parse_max_memory('{"0":"38GiB","1":"60GiB","cpu":"300GiB"}') == {
        0: "38GiB",
        1: "60GiB",
        "cpu": "300GiB",
    }
    with pytest.raises(argparse.ArgumentTypeError):
        parse_max_memory("[]")


def test_rotary_device_uses_module_buffer_then_fallback() -> None:
    class Rotary(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.register_buffer("inv_freq", torch.ones(2))

        def forward(self, values, positions):
            return values, values

    class Base:
        rotary_emb = Rotary()

    class Model:
        model = Base()

    assert rotary_device(Model(), "meta").type == "cpu"


def test_standardize_cli_is_explicitly_selectable(tmp_path) -> None:
    args = build_parser().parse_args(
        [
            "--prompt-file",
            str(tmp_path / "prompts.txt"),
            "--output-mapper",
            str(tmp_path / "mapper.safetensors"),
            "--output-manifest",
            str(tmp_path / "manifest.json"),
            "--standardize",
            "--source-nf4",
            "--source-max-memory",
            '{"0":"20GiB","cpu":"64GiB"}',
        ]
    )
    assert args.standardize is True
    assert args.source_nf4 is True
    assert args.source_max_memory == {0: "20GiB", "cpu": "64GiB"}


def test_source_loader_kwargs_preserve_bf16_default_and_pin_nf4_to_gpu_zero() -> None:
    bf16 = source_loader_kwargs(torch, nf4=False, max_memory=None)
    assert bf16["device_map"] == {"": "cuda:0"}
    assert bf16["torch_dtype"] is torch.bfloat16
    assert "quantization_config" not in bf16

    captured = {}

    def fake_config(**kwargs):
        captured.update(kwargs)
        return "nf4-config"

    nf4 = source_loader_kwargs(
        torch,
        nf4=True,
        max_memory={0: "20GiB", "cpu": "64GiB"},
        quantization_config_factory=fake_config,
    )
    assert nf4["device_map"] == {"": "cuda:0"}
    assert nf4["max_memory"] == {0: "20GiB", "cpu": "64GiB"}
    assert nf4["quantization_config"] == "nf4-config"
    assert captured == {
        "load_in_4bit": True,
        "bnb_4bit_compute_dtype": torch.bfloat16,
        "bnb_4bit_quant_type": "nf4",
        "bnb_4bit_use_double_quant": True,
    }
