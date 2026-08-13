# pyright: reportMissingImports=false, reportUnknownMemberType=false, reportUnknownVariableType=false, reportUnknownParameterType=false
from __future__ import annotations

import subprocess
import sys

import pytest


def _torch_usable() -> bool:
    return (
        subprocess.run(
            [sys.executable, "-c", "import torch"],
            check=False,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        ).returncode
        == 0
    )


pytestmark = pytest.mark.skipif(not _torch_usable(), reason="torch unavailable")


def _angles(seq: int, dim: int):
    import torch

    half = dim // 2
    base = torch.arange(seq * half, dtype=torch.float64).reshape(seq, half) / 17.0
    return torch.cos(base), torch.sin(base)


def test_rope_round_trip_half_split_cache_tensor() -> None:
    import torch
    from router.research.real_kv_transfer.rope import apply_rope, invert_rope

    values = torch.randn(2, 3, 5, 8, dtype=torch.float64)
    cos, sin = _angles(seq=5, dim=8)

    rotated = apply_rope(values, cos, sin)
    restored = invert_rope(rotated, cos, sin)

    assert torch.allclose(restored, values, atol=1e-12, rtol=1e-12)


def test_rope_matches_llama_qwen_half_split_formula_with_full_angles() -> None:
    import torch
    from router.research.real_kv_transfer.rope import apply_rope

    values = torch.randn(1, 2, 4, 6, dtype=torch.float64)
    cos_half, sin_half = _angles(seq=4, dim=6)
    cos = torch.cat((cos_half, cos_half), dim=-1)
    sin = torch.cat((sin_half, sin_half), dim=-1)
    first, second = values[..., :3], values[..., 3:]
    expected = torch.cat(
        (first * cos_half - second * sin_half, second * cos_half + first * sin_half),
        dim=-1,
    )

    assert torch.allclose(apply_rope(values, cos, sin), expected, atol=1e-12, rtol=1e-12)


def test_rope_supports_batched_common_angle_shape() -> None:
    import torch
    from router.research.real_kv_transfer.rope import apply_rope, invert_rope

    values = torch.randn(2, 4, 3, 8, dtype=torch.float32)
    cos_half, sin_half = _angles(seq=3, dim=8)
    cos = cos_half.to(torch.float32).unsqueeze(0).expand(2, -1, -1)
    sin = sin_half.to(torch.float32).unsqueeze(0).expand(2, -1, -1)

    restored = invert_rope(apply_rope(values, cos, sin), cos, sin)

    assert torch.allclose(restored, values, atol=1e-5, rtol=1e-5)


def test_rope_rejects_invalid_input() -> None:
    import torch
    from router.research.real_kv_transfer.rope import apply_rope

    values = torch.randn(1, 1, 2, 7)
    cos = torch.ones(2, 7)
    sin = torch.zeros(2, 7)

    with pytest.raises(ValueError, match="even"):
        apply_rope(values, cos, sin)
