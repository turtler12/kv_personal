"""Round 2 gen-eval: an eval's map is placed once (``SlotMap.to(device, map dtype)``) and applied as one GEMM when its
means are shared across heads.

* A map cast once to bf16 applies bitwise like the fp32 map cast at every call (the same cast, done once).
* The one-GEMM apply equals the old per-head einsum (a materialised [B, H, T, d_in] centred copy, ``mapper.py``
  ``_apply_head_maps``, re-implemented here) to float precision: H = 1 / 8, centred (G = 1) and uncentred, with and
  without y_mean and an MLP residual."""

from __future__ import annotations

from dataclasses import replace

import pytest
import torch

from kvt.maps.artifact import MlpResidual, SlotLayerMap, SlotMap


def _layer(heads: int, centred: bool, y_mean: bool, mlp: bool, seed: int = 0) -> SlotLayerMap:
    g = torch.Generator().manual_seed(seed)
    d_in, hd = 48, 8
    r = lambda *s: torch.randn(*s, generator=g)   # noqa: E731
    return SlotLayerMap(target_layer=0, target_slot="k", inputs=((0, "k"), (1, "k")), heads=heads,
                        W=r(d_in, heads * hd) / 7, x_mean=r(1, d_in) if centred else None,
                        y_mean=r(heads * hd) if y_mean else None,
                        mlp=MlpResidual(up=r(d_in, 5), b1=r(5), down=r(5, heads * hd), activation="gelu_erf")
                        if mlp else None)


def _old_apply(m: SlotLayerMap, x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    """The round-1 apply (per-head einsum on a centred [B, H, T, d_in] copy when heads > 1)."""
    x = x.to(dtype)
    W = m.W.to(dtype)
    xm = None if m.x_mean is None else m.x_mean.to(dtype)
    ym = None if m.y_mean is None else m.y_mean.to(dtype)
    H, hd = m.heads, m.d_out // m.heads
    if H == 1:
        y = (x if xm is None else x - xm[0]) @ W
        y = y if ym is None else y + ym
    else:
        Wh = W.reshape(m.d_in, H, hd).permute(1, 0, 2).contiguous()
        xm_h = x.new_zeros(H, m.d_in) if xm is None else xm.expand(H, m.d_in)
        out = torch.einsum("bhsf,hfd->bhsd", x.unsqueeze(1) - xm_h[None, :, None, :], Wh)
        if ym is not None:
            out = out + ym.reshape(H, hd)[None, :, None, :]
        y = out.permute(0, 2, 1, 3).reshape(x.shape[0], x.shape[1], m.d_out)
    if m.mlp is not None:
        y = y + m.mlp(x if xm is None else x - xm[0], dtype)
    return y


@pytest.mark.parametrize("heads", [1, 8])
@pytest.mark.parametrize("centred", [False, True])
@pytest.mark.parametrize("extras", [False, True])
def test_one_gemm_equals_per_head_einsum(heads: int, centred: bool, extras: bool) -> None:
    m = _layer(heads, centred, y_mean=extras, mlp=extras)
    x = torch.randn(2, 33, m.d_in, generator=torch.Generator().manual_seed(1))
    got, want = m.apply(x, dtype=torch.float32), _old_apply(m, x, torch.float32)
    assert float((got - want).abs().max() / want.abs().max()) <= 1e-5
    got16, want16 = m.apply(x, dtype=torch.bfloat16), _old_apply(m, x, torch.bfloat16)
    assert float((got16.float() - want16.float()).abs().max() / want16.float().abs().max()) <= 2e-2


def test_cast_once_is_the_same_cast() -> None:
    layers = (_layer(8, True, True, True, seed=2), replace(_layer(8, False, True, False, seed=3), target_layer=1))
    sm = SlotMap(source={"m": "a"}, receiver={"m": "b"}, n_target_layers=2, layers=layers, meta={})
    g = torch.Generator().manual_seed(4)
    src = {"k": [torch.randn(1, 20, 24, generator=g), torch.randn(1, 20, 24, generator=g)]}
    for dt in (torch.bfloat16, torch.float32):
        placed = sm.to(lambda m: "cpu", dt)
        assert all(t.dtype == dt for m in placed.layers for t in m.tensors().values())
        for a, b in zip(sm.apply(src, dtype=dt)["k"], placed.apply(src, dtype=dt)["k"], strict=True):
            assert torch.equal(a, b)
