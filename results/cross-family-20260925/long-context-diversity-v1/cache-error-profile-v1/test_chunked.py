from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import pytest
import torch


HERE = Path(__file__).resolve().parent


def load() -> Any:
    spec = importlib.util.spec_from_file_location("cache_error_chunked", HERE / "chunked.py")
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


CHUNKED = load()


class PointwiseMapper(torch.nn.Module):
    scale: torch.nn.Parameter
    bias_buffer: torch.Tensor

    def __init__(self) -> None:
        super().__init__()
        self.scale = torch.nn.Parameter(torch.tensor(2.0), requires_grad=False)
        self.register_buffer("bias_buffer", torch.tensor(3.0))
        self.calls: list[int] = []
        self.eval()

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        self.calls.append(int(source.shape[1]))
        values = source[0, :, 0] * self.scale + self.bias_buffer
        return values[None, :, None].expand(36, -1, 2048)


def source(tokens: int = 130) -> torch.Tensor:
    value = torch.zeros((22, tokens, 512), dtype=torch.float32)
    value[0, :, 0] = torch.arange(tokens, dtype=torch.float32)
    return value


def test_actual_geometry_is_filled_in_contiguous_bounded_chunks() -> None:
    mapper = PointwiseMapper()
    prediction = CHUNKED.predict_chunked(mapper, source(), chunk_tokens=64)
    assert mapper.calls == [64, 64, 2]
    assert prediction.shape == (36, 130, 2048)
    assert prediction.dtype == torch.float32 and prediction.device.type == "cpu"
    assert torch.equal(prediction[0, :, 0], torch.arange(130) * 2 + 3)
    assert torch.equal(prediction[0], prediction[-1])


def test_chunked_matches_one_call_for_a_pointwise_mapper() -> None:
    value = source(5)
    full_mapper = PointwiseMapper()
    with torch.inference_mode():
        expected = full_mapper(value).clone()
    chunk_mapper = PointwiseMapper()
    observed = CHUNKED.predict_chunked(chunk_mapper, value, chunk_tokens=2)
    assert chunk_mapper.calls == [2, 2, 1]
    assert torch.equal(observed, expected)


@pytest.mark.parametrize(
    ("value", "message"),
    [
        (torch.zeros(21, 2, 512), "shape"),
        (torch.zeros(22, 0, 512), "shape"),
        (torch.zeros(22, 2, 511), "shape"),
        (torch.zeros(22, 2, 512, dtype=torch.bfloat16), "CPU FP32"),
        (torch.full((22, 2, 512), float("nan")), "finite"),
        (torch.empty((22, 2, 512), device="meta"), "CPU FP32"),
    ],
)
def test_invalid_source_rejected(value: torch.Tensor, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        CHUNKED.predict_chunked(PointwiseMapper(), value)


@pytest.mark.parametrize("chunk_tokens", [0, -1, 1.5, True])
def test_invalid_chunk_size_rejected(chunk_tokens: Any) -> None:
    with pytest.raises(ValueError, match="positive integer"):
        CHUNKED.predict_chunked(PointwiseMapper(), source(2), chunk_tokens)


def test_mapper_must_be_frozen_cpu_eval() -> None:
    mapper = PointwiseMapper()
    mapper.train()
    with pytest.raises(ValueError, match="evaluation"):
        CHUNKED.predict_chunked(mapper, source(2))
    mapper.eval()
    mapper.scale.requires_grad_(True)
    with pytest.raises(ValueError, match="frozen"):
        CHUNKED.predict_chunked(mapper, source(2))


class BadMapper(PointwiseMapper):
    behavior = "shape"

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        if self.behavior == "shape":
            return torch.zeros((36, source.shape[1], 2047))
        if self.behavior == "dtype":
            return torch.zeros((36, source.shape[1], 2048), dtype=torch.float64)
        if self.behavior == "nonfinite":
            return torch.full((36, source.shape[1], 2048), float("inf"))
        if self.behavior == "source-mutation":
            source.add_(1)
            return torch.zeros((36, source.shape[1], 2048))
        self.bias_buffer.add_(1)
        return torch.zeros((36, source.shape[1], 2048))


@pytest.mark.parametrize(
    ("behavior", "error", "message"),
    [
        ("shape", ValueError, "chunk output"),
        ("dtype", ValueError, "chunk output"),
        ("nonfinite", FloatingPointError, "nonfinite"),
        ("source-mutation", RuntimeError, "source"),
        ("buffer-mutation", RuntimeError, "parameters or buffers"),
    ],
)
def test_bad_mapper_output_or_mutation_fails(
    behavior: str, error: type[Exception], message: str
) -> None:
    mapper = BadMapper()
    mapper.behavior = behavior
    with pytest.raises(error, match=message):
        CHUNKED.predict_chunked(mapper, source(2))
