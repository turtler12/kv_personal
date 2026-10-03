"""Memory-bounded CPU execution for the frozen pointwise cache translator."""

from __future__ import annotations

import torch


SOURCE_LAYERS = 22
SOURCE_WIDTH = 512
TARGET_LAYERS = 36
TARGET_WIDTH = 2048


def _module_tensors(mapper: torch.nn.Module) -> tuple[torch.Tensor, ...]:
    return tuple(mapper.parameters()) + tuple(mapper.buffers())


def predict_chunked(
    mapper: torch.nn.Module, source: torch.Tensor, chunk_tokens: int = 64
) -> torch.Tensor:
    """Run the unchanged tokenwise mapper in bounded contiguous token chunks."""
    if not isinstance(mapper, torch.nn.Module):
        raise ValueError("mapper must be a torch module")
    if mapper.training:
        raise ValueError("mapper must be in evaluation mode")
    if (not isinstance(source, torch.Tensor) or source.device.type != "cpu"
            or source.dtype != torch.float32 or source.ndim != 3
            or source.shape[0] != SOURCE_LAYERS or source.shape[1] <= 0
            or source.shape[2] != SOURCE_WIDTH):
        raise ValueError("source must be CPU FP32 with shape [22,T,512]")
    if not bool(torch.isfinite(source).all().item()):
        raise ValueError("source must be finite")
    if (isinstance(chunk_tokens, bool) or not isinstance(chunk_tokens, int)
            or chunk_tokens <= 0):
        raise ValueError("chunk_tokens must be a positive integer")

    tensors = _module_tensors(mapper)
    if not tensors:
        raise ValueError("mapper must have frozen parameters or buffers")
    if any(tensor.device.type != "cpu" for tensor in tensors):
        raise ValueError("mapper tensors must remain on CPU")
    if any(parameter.requires_grad or parameter.grad is not None
           for parameter in mapper.parameters()):
        raise ValueError("mapper parameters must remain frozen")
    versions = tuple(tensor._version for tensor in tensors)
    source_version = source._version
    prediction = torch.empty(
        (TARGET_LAYERS, source.shape[1], TARGET_WIDTH),
        dtype=torch.float32,
        device="cpu",
    )
    with torch.inference_mode():
        for start in range(0, source.shape[1], chunk_tokens):
            stop = min(start + chunk_tokens, source.shape[1])
            chunk = mapper(source[:, start:stop, :])
            expected = (TARGET_LAYERS, stop - start, TARGET_WIDTH)
            if (not isinstance(chunk, torch.Tensor) or tuple(chunk.shape) != expected
                    or chunk.device.type != "cpu" or chunk.dtype != torch.float32):
                raise ValueError("mapper chunk output must be CPU FP32 [36,C,2048]")
            if not bool(torch.isfinite(chunk).all().item()):
                raise FloatingPointError("mapper chunk output is nonfinite")
            prediction[:, start:stop, :].copy_(chunk)
            del chunk
    if source._version != source_version:
        raise RuntimeError("mapper mutated the source tensor")
    if tuple(tensor._version for tensor in tensors) != versions:
        raise RuntimeError("mapper mutated frozen parameters or buffers")
    if not bool(torch.isfinite(prediction).all().item()):
        raise FloatingPointError("chunked prediction is nonfinite")
    return prediction


__all__ = ["predict_chunked"]
