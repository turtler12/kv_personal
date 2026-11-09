"""Low-rank soft-prefix mapper shared by training and inference."""

from __future__ import annotations

from typing import Any


def runtime_imports() -> tuple[Any, Any]:
    import torch
    from torch import nn

    return torch, nn


def build_mapper(source_width: int, target_width: int, rank: int, prefix_tokens: int):
    torch, nn = runtime_imports()

    class SoftPrefixMapper(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.norm = nn.LayerNorm(source_width)
            self.down = nn.Linear(source_width, rank, bias=False)
            self.up = nn.Linear(rank, target_width * prefix_tokens, bias=False)
            self.scale = nn.Parameter(torch.tensor(0.01))

        def forward(self, pooled):
            batch = pooled.shape[0]
            mapped = self.up(torch.nn.functional.gelu(self.down(self.norm(pooled))))
            return (self.scale * mapped).view(batch, prefix_tokens, target_width)

    return SoftPrefixMapper()


def mapper_metadata(source: Any, target: Any, rank: int, prefix_tokens: int) -> dict[str, object]:
    return {
        "schema": "qwen-soft-prefix-mapper.v1",
        "source_width": int(source.config.hidden_size),
        "target_width": int(target.config.hidden_size),
        "rank": rank,
        "prefix_tokens": prefix_tokens,
    }


def load_mapper(path, source: Any, target: Any, device: Any):
    torch, _ = runtime_imports()
    payload = torch.load(path, map_location="cpu", weights_only=True)
    metadata = payload["metadata"]
    expected = (int(source.config.hidden_size), int(target.config.hidden_size))
    actual = (int(metadata["source_width"]), int(metadata["target_width"]))
    if actual != expected:
        raise ValueError(f"mapper geometry mismatch: checkpoint={actual}, models={expected}")
    mapper = build_mapper(*actual, int(metadata["rank"]), int(metadata["prefix_tokens"]))
    mapper.load_state_dict(payload["state_dict"], strict=True)
    return mapper.to(device).eval(), metadata

