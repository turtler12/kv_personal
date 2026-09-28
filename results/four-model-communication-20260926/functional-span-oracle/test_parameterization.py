from __future__ import annotations

# pyright: reportMissingImports=false

import importlib.util
import sys
from pathlib import Path

import torch
from torch.autograd import gradcheck


SCRIPT = Path(__file__).with_name("parameterization.py")
SPEC = importlib.util.spec_from_file_location("functional_span_parameterization", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
PARAM = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = PARAM
SPEC.loader.exec_module(PARAM)


def fixture() -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(20260927)
    decoder = torch.randn(2, 3, 8, generator=generator)
    residual_up = torch.randn(2, 1, 8, generator=generator)
    bias = torch.randn(2, 1, 8, generator=generator)
    scale = torch.rand(2, 1, 8, generator=generator) + 0.2
    mean = torch.randn(2, 1, 8, generator=generator)
    native = torch.randn(2, 5, 8, generator=generator)
    return native, decoder, residual_up, bias, scale, mean


def test_initial_values_membership_buffers_and_comparator_independence() -> None:
    span, full, oracle, metadata = PARAM.build_parameterizations(*fixture())
    assert metadata["rank"] == 4
    assert span.coefficients.shape == (2, 5, 4)
    assert full.normalized.shape == (2, 5, 8)
    assert list(oracle.parameters()) == []
    assert set(dict(span.named_buffers())) == {"basis", "center", "scale"}
    assert set(dict(full.named_buffers())) == {"center", "scale"}
    assert set(dict(oracle.named_buffers())) == {"content"}
    assert torch.allclose(span.content(), full.content(), atol=2e-6, rtol=2e-6)

    optimizer = torch.optim.SGD(span.parameters(), lr=0.05)
    target = torch.randn_like(span.content())
    optimizer.zero_grad()
    (span.content() - target).square().mean().backward()
    optimizer.step()
    normalized = (span.content() - span.center[:, None]) / span.scale[:, None]
    residual = normalized - torch.einsum("ltf,lrf->ltr", normalized, span.basis) @ span.basis
    assert residual.abs().max() < 3e-6

    before = span.content().detach().clone()
    full.normalized.data.add_(0.1)
    assert torch.equal(span.content(), before)
    assert not torch.allclose(full.content(), before)


def test_decode_span_values_gradients_and_gradcheck() -> None:
    generator = torch.Generator().manual_seed(9)
    coefficients = torch.randn(2, 3, 2, generator=generator, dtype=torch.float64, requires_grad=True)
    basis = torch.randn(2, 2, 5, generator=generator, dtype=torch.float64)
    center = torch.randn(2, 5, generator=generator, dtype=torch.float64)
    scale = torch.rand(2, 5, generator=generator, dtype=torch.float64) + 0.5
    expected = torch.stack(
        [(coefficients[layer] @ basis[layer]) * scale[layer] + center[layer] for layer in range(2)]
    )
    actual = PARAM.decode_span(coefficients, basis, center, scale)
    assert torch.allclose(actual, expected, atol=1e-12, rtol=1e-12)
    assert gradcheck(
        lambda value: PARAM.decode_span(value, basis, center, scale),
        (coefficients,),
        eps=1e-6,
        atol=1e-5,
        rtol=1e-3,
    )
    actual.square().sum().backward()
    assert coefficients.grad is not None
    assert torch.isfinite(coefficients.grad).all()
    assert coefficients.grad.abs().sum() > 0


def test_unequal_layer_rank_and_invalid_scale_fail_closed() -> None:
    decoder = torch.zeros(2, 2, 4)
    residual = torch.zeros(2, 1, 4)
    decoder[0, 0, 0] = 1
    decoder[0, 1, 1] = 1
    decoder[1, 0, 0] = 1
    try:
        PARAM.normalized_bases(decoder, residual)
    except ValueError as error:
        assert "equal layer ranks" in str(error)
    else:
        raise AssertionError("unequal per-layer ranks were accepted")

    bias = torch.zeros(2, 4)
    mean = torch.zeros(2, 4)
    for scale in (torch.zeros(2, 4), torch.full((2, 4), float("nan"))):
        try:
            PARAM.affine_center_scale(bias, scale, mean)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid y_scale was accepted")


def test_real_tiny_phi_dynamic_cache_preserves_gradient_without_prefix_replay() -> None:
    from transformers import Phi3Config, Phi3ForCausalLM

    repo = Path(__file__).resolve().parents[3]
    sys.path.insert(0, str(repo / "research"))
    from router.research.real_kv_transfer.mesh_architectures import content_to_cache

    torch.manual_seed(13)
    model = Phi3ForCausalLM(
        Phi3Config(
            vocab_size=41,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=64,
            original_max_position_embeddings=32,
            rope_scaling={
                "type": "longrope",
                "short_factor": [1.0] * 4,
                "long_factor": [2.0] * 4,
            },
            bos_token_id=1,
            eos_token_id=2,
            pad_token_id=0,
        )
    ).eval()
    model.requires_grad_(False)
    prefix_tokens = 3
    suffix_ids = torch.tensor([[7, 11]])
    width = 2 * 4 * 8
    native = torch.randn(2, prefix_tokens, width)
    directions = torch.randn(2, 3, width)
    residual = torch.randn(2, 1, width)
    zeros = torch.zeros(2, 1, width)
    ones = torch.ones(2, 1, width)
    span, _full, _oracle, _metadata = PARAM.build_parameterizations(
        native, directions, residual, zeros, ones, zeros
    )
    cache = content_to_cache(span.content(), model)
    assert cache.get_seq_length() == prefix_tokens
    output = model(input_ids=suffix_ids, past_key_values=cache, use_cache=False)
    assert output.logits.shape[:2] == suffix_ids.shape
    output.logits.float().square().mean().backward()
    assert span.coefficients.grad is not None
    assert torch.isfinite(span.coefficients.grad).all()
    assert span.coefficients.grad.abs().sum() > 0
    assert cache.get_seq_length() == prefix_tokens + suffix_ids.shape[1]
