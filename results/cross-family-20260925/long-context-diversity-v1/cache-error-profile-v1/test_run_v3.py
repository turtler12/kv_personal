from __future__ import annotations

import importlib.util
from pathlib import Path

import torch
import pytest


def load(name: str, file: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(file))
    assert spec is not None and spec.loader is not None
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


RUN = load("cpu_error_run_v3_test", "run-v3.py")
CHUNK = load("cpu_error_chunk_v3_test", "chunked.py")


class Pointwise(torch.nn.Module):
    scale: torch.Tensor

    def __init__(self, mutate: bool = False) -> None:
        super().__init__()
        self.register_buffer("scale", torch.tensor(2.0))
        self.mutate = mutate

    def forward(self, source: torch.Tensor) -> torch.Tensor:
        if self.mutate:
            source.add_(1)
        return (source[:1, :, :1] * self.scale).expand(36, -1, 2048).clone()


def test_actual_chunk_helper_accepts_source_created_inside_outer_inference_mode() -> None:
    mapper = Pointwise().eval()
    with torch.inference_mode():
        captured = torch.ones((22, 130, 512), dtype=torch.bfloat16)
        assert captured.is_inference()
        source = RUN.make_versioned_source(captured)
        assert source.dtype == torch.float32 and not source.is_inference()
        version = source._version
        prediction = CHUNK.predict_chunked(mapper, source)
        assert tuple(prediction.shape) == (36, 130, 2048)
        assert torch.equal(prediction, torch.full_like(prediction, 2.0))
        assert source._version == version and torch.equal(captured, torch.ones_like(captured))


def test_source_mutation_guard_survives_outer_inference_context() -> None:
    mapper = Pointwise(mutate=True).eval()
    with torch.inference_mode():
        captured = torch.ones((22, 130, 512), dtype=torch.bfloat16)
        source = RUN.make_versioned_source(captured)
        with pytest.raises(RuntimeError, match="mutated the source"):
            CHUNK.predict_chunked(mapper, source)
        assert torch.equal(captured, torch.ones_like(captured))
