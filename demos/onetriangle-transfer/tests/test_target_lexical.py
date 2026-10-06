from __future__ import annotations

from collections import Counter
from pathlib import Path
import sys

import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM


DEMO = Path(__file__).parents[1]
ROOT = Path(__file__).parents[3]
sys.path.insert(0, str(DEMO))
sys.path.insert(0, str(ROOT / "research"))

from router.research.real_kv_transfer.cross_family_multigpu import (  # noqa: E402
    _capture_content_to_device,
)
from target_lexical import target_layer0_lexical_features  # noqa: E402


def _model(layers: int = 2) -> Qwen3ForCausalLM:
    torch.manual_seed(31)
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
    )
    return Qwen3ForCausalLM(config).eval().requires_grad_(False)


def test_features_match_native_prerope_kv_and_repository_capture_layout() -> None:
    model = _model()
    ids = torch.tensor([[3, 7, 11, 19, 23]], dtype=torch.long)
    captured = {}

    def capture_key(_module, _inputs, output):
        captured["key"] = output.detach()

    def capture_value(_module, _inputs, output):
        captured["value"] = output.detach()

    layer = model.model.layers[0]
    handles = [
        layer.self_attn.k_norm.register_forward_hook(capture_key),
        layer.self_attn.v_proj.register_forward_hook(capture_value),
    ]
    try:
        with torch.inference_mode():
            native = model(input_ids=ids, use_cache=True)
    finally:
        for handle in handles:
            handle.remove()

    expected = torch.cat(
        (
            captured["key"][0].flatten(1).float(),
            captured["value"].reshape(1, ids.shape[1], 2, 8)[0].flatten(1).float(),
        ),
        dim=-1,
    )
    observed = target_layer0_lexical_features(model, ids)
    assert observed.shape == (ids.shape[1], 2 * 2 * 8)
    torch.testing.assert_close(observed, expected, rtol=0, atol=0)

    repository_content = _capture_content_to_device(
        native.past_key_values, model, torch.device("cpu")
    )
    torch.testing.assert_close(
        observed,
        repository_content[0],
        rtol=2e-5,
        atol=2e-5,
    )


def test_helper_runs_only_embedding_norm_and_layer0_kv_projection() -> None:
    model = _model(layers=3)
    ids = torch.tensor([[2, 5, 9]], dtype=torch.long)
    counts = Counter()
    handles = []

    def count(name):
        def hook(_module, _inputs, _output):
            counts[name] += 1

        return hook

    layer0 = model.model.layers[0]
    modules = {
        "embedding": model.model.embed_tokens,
        "input_norm": layer0.input_layernorm,
        "k_proj": layer0.self_attn.k_proj,
        "v_proj": layer0.self_attn.v_proj,
        "k_norm": layer0.self_attn.k_norm,
        "q_proj": layer0.self_attn.q_proj,
        "attention": layer0.self_attn,
        "o_proj": layer0.self_attn.o_proj,
        "mlp": layer0.mlp,
        "later_1": model.model.layers[1],
        "later_2": model.model.layers[2],
    }
    for name, module in modules.items():
        handles.append(module.register_forward_hook(count(name)))
    try:
        target_layer0_lexical_features(model, ids)
    finally:
        for handle in handles:
            handle.remove()

    assert counts == Counter(
        {"embedding": 1, "input_norm": 1, "k_proj": 1, "v_proj": 1, "k_norm": 1}
    )


@pytest.mark.parametrize(
    "ids",
    [
        torch.empty((1, 0), dtype=torch.long),
        torch.ones((2, 3), dtype=torch.long),
        torch.ones((1, 3), dtype=torch.float32),
        torch.ones((3,), dtype=torch.long),
    ],
)
def test_input_contract_rejects_non_batch1_nonempty_long_ids(ids) -> None:
    with pytest.raises(ValueError, match="nonempty torch.long"):
        target_layer0_lexical_features(_model(), ids)


def test_receiver_must_be_qwen3_frozen_and_eval() -> None:
    model = _model()
    ids = torch.tensor([[1, 2]], dtype=torch.long)
    model.train()
    with pytest.raises(ValueError, match="eval mode"):
        target_layer0_lexical_features(model, ids)
    model.eval().requires_grad_(True)
    with pytest.raises(ValueError, match="must be frozen"):
        target_layer0_lexical_features(model, ids)
    model.requires_grad_(False)
    model.config.model_type = "not-qwen"
    with pytest.raises(ValueError, match="Qwen3"):
        target_layer0_lexical_features(model, ids)
