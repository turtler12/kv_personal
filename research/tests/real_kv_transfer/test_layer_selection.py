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


def test_score_layers_same_head_recovers_good_layers() -> None:
    import torch
    from router.research.real_kv_transfer.layer_selection import (
        score_layers_same_head,
        select_top_k_layers,
    )

    torch.manual_seed(1)
    layers, batch, heads, seq, dim = 3, 2, 2, 8, 4
    source_k = torch.randn(layers, batch, heads, seq, dim, dtype=torch.float64)
    source_v = torch.randn(layers, batch, heads, seq, dim, dtype=torch.float64)
    target_k = source_k.clone()
    target_v = source_v.clone()
    target_k[2] = torch.randn(batch, heads, seq, dim, dtype=torch.float64)
    target_v[2] = torch.randn(batch, heads, seq, dim, dtype=torch.float64)

    scores = score_layers_same_head(source_k, source_v, target_k, target_v, return_maps=True)

    assert scores[0].mean_r2 == pytest.approx(1.0, abs=1e-10)
    assert scores[1].mean_r2 == pytest.approx(1.0, abs=1e-10)
    assert scores[0].key_map is not None
    assert select_top_k_layers(scores, 2) == (0, 1)


def test_top_k_layer_selection_is_deterministic_with_ties() -> None:
    from router.research.real_kv_transfer.layer_selection import LayerScore, select_top_k_layers

    scores = [
        LayerScore(layer=4, key_r2=0.5, value_r2=0.5, mean_r2=0.5),
        LayerScore(layer=2, key_r2=0.9, value_r2=0.7, mean_r2=0.8),
        LayerScore(layer=1, key_r2=0.8, value_r2=0.8, mean_r2=0.8),
        LayerScore(layer=3, key_r2=0.1, value_r2=0.9, mean_r2=0.5),
    ]

    assert select_top_k_layers(scores, 3) == (1, 2, 3)


def test_score_layers_rejects_nonfinite_and_shape_mismatch() -> None:
    import torch
    from router.research.real_kv_transfer.layer_selection import score_layers_same_head

    source = torch.randn(2, 1, 1, 3, 4)
    target = source.clone()
    with pytest.raises(ValueError, match="same shape"):
        score_layers_same_head(source, source, target[:1], target)

    bad = source.clone()
    bad[0, 0, 0, 0, 0] = float("inf")
    with pytest.raises(ValueError, match="finite"):
        score_layers_same_head(bad, source, target, target)
