from __future__ import annotations

import copy
import sys
from pathlib import Path

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "research"))

from router.research.real_kv_transfer.cross_family_prefill import CacheTranslator  # noqa: E402

from streamed_mapper import (  # noqa: E402
    backward_global_cache_mse,
    configure_residual_only,
    detached_cpu_bf16_capture,
    iter_layer_chunks,
)


def _mapper() -> CacheTranslator:
    torch.manual_seed(1701)
    mapper = CacheTranslator(3, 5, 4, 6, rank=3)
    with torch.no_grad():
        mapper.x_mean.normal_(std=0.2)
        mapper.x_scale.uniform_(0.7, 1.4)
        mapper.y_mean.normal_(std=0.2)
        mapper.y_scale.uniform_(0.7, 1.4)
        mapper.weight.normal_(std=0.25)
        mapper.bias.normal_(std=0.15)
        mapper.down.normal_(std=0.2)
        mapper.up.normal_(std=0.2)
    return mapper


def _capture(tokens: int, seed: int) -> dict[str, torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    source = torch.randn(3, tokens, 5, generator=generator)
    target = torch.randn(4, tokens, 6, generator=generator)
    return detached_cpu_bf16_capture(source, target)


def _full_global_mse(
    mapper: CacheTranslator,
    captures: list[dict[str, torch.Tensor]],
    loss_coefficient: float,
) -> torch.Tensor:
    # Independent transcription of hardest_record_color_objective_v1:
    # normalize by the frozen mapper output scale, mean each context, then give
    # every context equal weight before applying mse_weight.
    context_losses = [
        (
            (mapper(capture["source"]) - capture["target"].float())
            / mapper.y_scale
        )
        .square()
        .mean()
        for capture in captures
    ]
    return loss_coefficient * torch.stack(context_losses).mean()


def test_chunk_predictions_match_full_forward_with_tail_and_source_selection() -> None:
    mapper = _mapper()
    capture = _capture(tokens=7, seed=22)
    assert mapper.selected.tolist() == [0, 1, 1, 2]

    chunks = list(
        iter_layer_chunks(mapper, capture["source"], token_chunk_size=3)
    )
    assert [(chunk.layer, chunk.start, chunk.stop) for chunk in chunks] == [
        (layer, start, min(start + 3, 7))
        for layer in range(4)
        for start in (0, 3, 6)
    ]
    streamed = torch.stack(
        [
            torch.cat([chunk.value for chunk in chunks if chunk.layer == layer])
            for layer in range(4)
        ]
    )
    # Chunk shape can change the CPU matmul accumulation order by one or two
    # FP32 ULPs while preserving the mapper computation.
    torch.testing.assert_close(
        streamed, mapper(capture["source"]), rtol=1e-6, atol=3e-7
    )


@pytest.mark.parametrize("use_checkpoint", [False, True])
def test_streamed_global_mse_matches_full_loss_gradients_and_adamw_update(
    use_checkpoint: bool,
) -> None:
    captures = [_capture(tokens=7, seed=31), _capture(tokens=5, seed=32)]
    loss_coefficient = 0.05
    reference = _mapper()
    streamed = copy.deepcopy(reference)
    reference_parameters = configure_residual_only(reference)
    streamed_parameters = configure_residual_only(streamed)
    reference_optimizer = torch.optim.AdamW(
        reference_parameters, lr=0.01, weight_decay=0.001, foreach=False
    )
    streamed_optimizer = torch.optim.AdamW(
        streamed_parameters, lr=0.01, weight_decay=0.001, foreach=False
    )

    reference_optimizer.zero_grad(set_to_none=True)
    expected_loss = _full_global_mse(reference, captures, loss_coefficient)
    expected_loss.backward()

    streamed_optimizer.zero_grad(set_to_none=True)
    result = backward_global_cache_mse(
        streamed,
        captures,
        token_chunk_size=3,
        loss_coefficient=loss_coefficient,
        use_checkpoint=use_checkpoint,
    )

    assert result.context_count == 2
    assert result.loss_coefficient == loss_coefficient
    assert result.loss == pytest.approx(float(expected_loss.detach()), rel=2e-7, abs=2e-7)
    for name in ("down", "up"):
        torch.testing.assert_close(
            getattr(streamed, name).grad,
            getattr(reference, name).grad,
            rtol=2e-6,
            atol=2e-7,
        )
    assert streamed.weight.grad is None and streamed.bias.grad is None

    reference_optimizer.step()
    streamed_optimizer.step()
    for name in ("down", "up"):
        torch.testing.assert_close(
            getattr(streamed, name),
            getattr(reference, name),
            rtol=2e-6,
            atol=2e-7,
        )
    for name in ("weight", "bias", "x_mean", "x_scale", "y_mean", "y_scale"):
        torch.testing.assert_close(
            streamed.state_dict()[name], reference.state_dict()[name], rtol=0, atol=0
        )


def test_capture_and_input_guards() -> None:
    mapper = _mapper()
    source = torch.randn(3, 4, 5)
    target = torch.randn(4, 4, 6)
    capture = detached_cpu_bf16_capture(source.requires_grad_(), target.requires_grad_())
    assert capture["source"].device.type == "cpu"
    assert capture["source"].dtype == torch.bfloat16
    assert not capture["source"].requires_grad and not capture["target"].requires_grad
    with pytest.raises(ValueError, match="positive integer"):
        list(iter_layer_chunks(mapper, capture["source"], token_chunk_size=0))
    with pytest.raises(ValueError, match="BF16"):
        list(iter_layer_chunks(mapper, source.detach(), token_chunk_size=2))
    with pytest.raises(ValueError, match="loss_coefficient"):
        backward_global_cache_mse(mapper, [capture], token_chunk_size=2, loss_coefficient=-1)


def test_checkpoint_saves_cpu_bf16_features_not_materialized_float_features() -> None:
    mapper = _mapper()
    capture = _capture(tokens=7, seed=44)
    configure_residual_only(mapper)
    saved: list[tuple[torch.device, torch.dtype, tuple[int, ...]]] = []

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        saved.append((tensor.device, tensor.dtype, tuple(tensor.shape)))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        chunk = next(
            iter_layer_chunks(
                mapper, capture["source"], token_chunk_size=3, use_checkpoint=True
            )
        )
        chunk.value.square().mean().backward()

    assert (torch.device("cpu"), torch.bfloat16, (3, 10)) in saved
    # On CPU this cannot prove CUDA residency behavior, but it does prove that
    # checkpoint receives/saves the compact CPU feature tensor, not an FP32 one.
    assert (torch.device("cpu"), torch.float32, (3, 10)) not in saved


@pytest.mark.parametrize(
    ("field", "bad_value", "message"),
    [
        ("source", float("nan"), "source capture must be finite"),
        ("source", float("inf"), "source capture must be finite"),
        ("target", float("nan"), "target capture must be finite"),
        ("target", float("-inf"), "target capture must be finite"),
    ],
)
def test_nonfinite_capture_rejected_before_any_backward_and_preserves_gradients(
    field: str, bad_value: float, message: str
) -> None:
    mapper = _mapper()
    configure_residual_only(mapper)
    mapper.down.grad = torch.randn_like(mapper.down)
    mapper.up.grad = torch.randn_like(mapper.up)
    before = {name: getattr(mapper, name).grad.clone() for name in ("down", "up")}
    valid = _capture(tokens=4, seed=51)
    invalid = _capture(tokens=4, seed=52)
    invalid[field][0, 0, 0] = bad_value

    with pytest.raises(ValueError, match=message):
        backward_global_cache_mse(
            mapper, [valid, invalid], token_chunk_size=2, loss_coefficient=0.05
        )

    for name, gradient in before.items():
        torch.testing.assert_close(getattr(mapper, name).grad, gradient, rtol=0, atol=0)


def test_empty_capture_rejected_before_any_backward_and_preserves_gradients() -> None:
    mapper = _mapper()
    configure_residual_only(mapper)
    mapper.down.grad = torch.randn_like(mapper.down)
    mapper.up.grad = torch.randn_like(mapper.up)
    before = {name: getattr(mapper, name).grad.clone() for name in ("down", "up")}
    valid = _capture(tokens=4, seed=61)
    empty = detached_cpu_bf16_capture(
        torch.empty(3, 0, 5), torch.empty(4, 0, 6)
    )

    with pytest.raises(ValueError, match="at least one token"):
        backward_global_cache_mse(
            mapper, [valid, empty], token_chunk_size=2, loss_coefficient=0.05
        )

    for name, gradient in before.items():
        torch.testing.assert_close(getattr(mapper, name).grad, gradient, rtol=0, atol=0)
