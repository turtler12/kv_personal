from __future__ import annotations

import copy
import inspect
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
CAMPAIGN = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO_ROOT / "research"))
sys.path.insert(0, str(CAMPAIGN))

from router.research.real_kv_transfer.cross_family_prefill import (  # noqa: E402
    CacheTranslator,
)

import canonical_mapper  # noqa: E402
import long_context_runtime  # noqa: E402
import long_context_runtime_v2  # noqa: E402
from canonical_mapper import (  # noqa: E402
    CANONICAL_TOKEN_BLOCK,
    configure_residual_only,
    detached_cpu_bf16_capture,
    iter_layer_chunks,
    predict_layer_chunk,
)


def _mapper() -> CacheTranslator:
    torch.manual_seed(9091)
    mapper = CacheTranslator(3, 5, 2, 6, rank=3)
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


def _source(tokens: int, seed: int = 123) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    target = torch.zeros(2, tokens, 6)
    return detached_cpu_bf16_capture(
        torch.randn(3, tokens, 5, generator=generator), target
    )["source"]


def _independent_canonical_interval(
    mapper: CacheTranslator,
    source: torch.Tensor,
    *,
    layer: int,
    start: int,
    stop: int,
) -> torch.Tensor:
    """Direct formula reference; deliberately does not call mapper helpers."""

    selected = int(mapper.selected[layer])
    pieces = []
    first_block = (start // CANONICAL_TOKEN_BLOCK) * CANONICAL_TOKEN_BLOCK
    for block_start in range(first_block, stop, CANONICAL_TOKEN_BLOCK):
        valid_stop = min(block_start + CANONICAL_TOKEN_BLOCK, source.shape[1])
        valid = torch.cat(
            (
                source[selected, block_start:valid_stop],
                source[0, block_start:valid_stop],
            ),
            dim=-1,
        )
        padded = torch.zeros(
            CANONICAL_TOKEN_BLOCK, valid.shape[-1], dtype=torch.bfloat16
        )
        padded[: valid.shape[0]].copy_(valid)
        x = (padded.float() - mapper.x_mean[layer]) / mapper.x_scale[layer]
        z = x @ mapper.weight[layer] + mapper.bias[layer]
        z = z + F.silu(x @ mapper.down[layer]) @ mapper.up[layer]
        full = (z * mapper.y_scale[layer] + mapper.y_mean[layer]).float()
        local_start = max(start, block_start) - block_start
        local_stop = min(stop, valid_stop) - block_start
        pieces.append(full[local_start:local_stop])
    return pieces[0] if len(pieces) == 1 else torch.cat(pieces)


def _partitioned(
    mapper: CacheTranslator,
    source: torch.Tensor,
    chunk_size: int,
    *,
    layer: int = 0,
) -> torch.Tensor:
    return torch.cat(
        [
            chunk.value
            for chunk in iter_layer_chunks(
                mapper,
                source,
                token_chunk_size=chunk_size,
                layers=[layer],
                use_checkpoint=False,
            )
        ]
    )


def test_interval_partition_invariance_is_exact_with_zero_padded_tail() -> None:
    mapper = _mapper()
    source = _source(1031)
    expected = _independent_canonical_interval(
        mapper, source, layer=0, start=0, stop=source.shape[1]
    )

    for chunk_size in (3, 8, 1024):
        actual = _partitioned(mapper, source, chunk_size)
        assert torch.equal(actual, expected)

    tail = predict_layer_chunk(
        mapper,
        source,
        layer=0,
        start=1024,
        stop=1031,
        use_checkpoint=False,
    )
    assert torch.equal(tail, expected[1024:])


def test_interval_crossing_canonical_boundary_matches_independent_blocks() -> None:
    mapper = _mapper()
    source = _source(1040, seed=456)
    expected = _independent_canonical_interval(
        mapper, source, layer=1, start=1019, stop=1027
    )
    actual = predict_layer_chunk(
        mapper,
        source,
        layer=1,
        start=1019,
        stop=1027,
        use_checkpoint=False,
    )
    assert actual.shape == (8, 6)
    assert torch.equal(actual, expected)


def test_partitioned_gradients_agree_with_independent_canonical_formula() -> None:
    source = _source(1031, seed=789)
    reference = _mapper()
    partitioned = copy.deepcopy(reference)
    configure_residual_only(reference)
    configure_residual_only(partitioned)

    expected = _independent_canonical_interval(
        reference, source, layer=0, start=0, stop=source.shape[1]
    )
    expected.square().mean().backward()

    actual = _partitioned(partitioned, source, 3)
    actual.square().mean().backward()

    for name in ("down", "up"):
        torch.testing.assert_close(
            getattr(partitioned, name).grad,
            getattr(reference, name).grad,
            rtol=3e-6,
            atol=3e-7,
        )
    assert partitioned.weight.grad is None and partitioned.bias.grad is None


def test_checkpoint_saves_only_canonical_cpu_bf16_inputs() -> None:
    mapper = _mapper()
    source = _source(1031, seed=987)
    configure_residual_only(mapper)
    saved: list[tuple[torch.device, torch.dtype, tuple[int, ...]]] = []

    def pack(tensor: torch.Tensor) -> torch.Tensor:
        saved.append((tensor.device, tensor.dtype, tuple(tensor.shape)))
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
        prediction = predict_layer_chunk(
            mapper,
            source,
            layer=0,
            start=1019,
            stop=1027,
            use_checkpoint=True,
        )
        prediction.square().mean().backward()

    canonical = (torch.device("cpu"), torch.bfloat16, (1024, 10))
    assert saved.count(canonical) == 2
    assert not any(
        device.type != "cpu" and shape == (1024, 10) for device, _dtype, shape in saved
    )
    assert not any(
        dtype == torch.float32 and shape == (1024, 10)
        for _device, dtype, shape in saved
    )


def test_runtime_v2_changes_only_mapper_import_and_preserves_public_signatures() -> (
    None
):
    assert (
        long_context_runtime_v2.iter_layer_chunks is canonical_mapper.iter_layer_chunks
    )
    assert (
        long_context_runtime.iter_layer_chunks is not canonical_mapper.iter_layer_chunks
    )
    for name in ("build_mapped_cache_chunked", "streamed_four_context_update"):
        assert inspect.signature(
            getattr(long_context_runtime_v2, name)
        ) == inspect.signature(getattr(long_context_runtime, name))
