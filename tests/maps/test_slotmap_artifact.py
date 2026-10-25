"""SlotMap (kvt-slotmap-v1): apply vs a numpy reference (fp32 / bf16), bitwise vs the old per-head eval apply, save /
load round trip, digest rules, per-head vs G = 1 means, the mlp residual, and validation."""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch

from kvt.maps.artifact import FORMAT, MlpResidual, SlotLayerMap, SlotMap
from kvt.store.atomic import load_safetensors, save_safetensors_atomic

GOLDEN = Path(__file__).resolve().parents[1] / "golden" / "P1-maps"
SRC_ID = {"hf_id": "tiny/src", "revision": "r1", "seq_prefix": ["<s>"]}
TGT_ID = {"hf_id": "tiny/tgt", "revision": "r2", "seq_prefix": []}
_erf = np.vectorize(math.erf)


# ------------------------------------------------------------------------------------------------- helpers
def _g(seed: int) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


def _gqa_layer(t: int, slot: str, *, heads: int = 4, hd: int = 8, band=(0, 1), G: int | None = 1,
               y_mean: bool = True, mlp_hidden: int = 0, seed: int = 0) -> SlotLayerMap:
    g = _g(seed)
    w = heads * hd                                            # source width per layer (same geometry as the target)
    d_in, d_out = len(band) * w, heads * hd
    mlp = None
    if mlp_hidden:
        mlp = MlpResidual(up=torch.randn(d_in, mlp_hidden, generator=g) * 0.2, b1=torch.randn(mlp_hidden, generator=g),
                          down=torch.randn(mlp_hidden, d_out, generator=g) * 0.2, activation="gelu_erf")
    return SlotLayerMap(target_layer=t, target_slot=slot, inputs=tuple((b, slot) for b in band), heads=heads,
                        W=torch.randn(d_in, d_out, generator=g) / math.sqrt(d_in),
                        x_mean=None if G is None else torch.randn(G, d_in, generator=g),
                        y_mean=torch.randn(d_out, generator=g) if y_mean else None, mlp=mlp)


def _gqa_map(**kw) -> SlotMap:
    layers = [_gqa_layer(t, s, seed=10 * t + (s == "v"), **kw) for t in (0, 2) for s in ("k", "v")]
    return SlotMap(source=SRC_ID, receiver=TGT_ID, n_target_layers=3, layers=tuple(layers), meta={"method": "test"})


def _src_slots(n_layers: int = 3, width: int = 32, B: int = 2, T: int = 5, seed: int = 1,
               slots=("k", "v")) -> dict[str, list[torch.Tensor | None]]:
    g = _g(seed)
    return {s: [torch.randn(B, T, width, generator=g) * 1.5 + 0.3 for _ in range(n_layers)] for s in slots}


def _np_ref(m: SlotLayerMap, x: np.ndarray, *, cast=lambda a: a) -> np.ndarray:
    """float64 reference: y[..., block g] = (x - x_mean[g]) @ W[:, block g] + y_mean[block g] (+ mlp(x - x_mean[0]))."""
    W = cast(m.W.double().numpy())
    H, hd = m.heads, m.d_out // m.heads
    xm = np.zeros((1, m.d_in)) if m.x_mean is None else cast(m.x_mean.double().numpy())
    ym = np.zeros(m.d_out) if m.y_mean is None else cast(m.y_mean.double().numpy())
    y = np.empty(x.shape[:-1] + (m.d_out,))
    for g in range(H):
        cols = slice(g * hd, (g + 1) * hd)
        y[..., cols] = (x - xm[g if xm.shape[0] > 1 else 0]) @ W[:, cols] + ym[cols]
    if m.mlp is not None:
        up, b1, down = (cast(t.double().numpy()) for t in (m.mlp.up, m.mlp.b1, m.mlp.down))
        h = (x - xm[0]) @ up + b1
        y = y + (0.5 * h * (1 + _erf(h / math.sqrt(2)))) @ down
    return y


def _bf16(a: np.ndarray) -> np.ndarray:
    return torch.from_numpy(np.ascontiguousarray(a)).to(torch.bfloat16).double().numpy()


def _cat(src, m: SlotLayerMap) -> torch.Tensor:
    return torch.cat([src[s][layer] for layer, s in m.inputs], -1)


# ------------------------------------------------------------------------------------------------- apply
@pytest.mark.parametrize("kw", [dict(G=1), dict(G=4), dict(G=None, y_mean=False), dict(G=1, mlp_hidden=6),
                                dict(G=None, y_mean=False, mlp_hidden=6), dict(heads=1, hd=32, G=1)])
def test_apply_matches_numpy_fp32_and_bf16(kw):
    sm = _gqa_map(**kw)
    src = _src_slots(width=kw.get("heads", 4) * kw.get("hd", 8))
    out32 = sm.apply(src, dtype=torch.float32)
    out16 = sm.apply(src, dtype=torch.bfloat16)
    assert set(out32) == {"k", "v"} and all(len(v) == 3 for v in out32.values())
    assert out32["k"][1] is None and out32["v"][1] is None
    for m in sm.layers:
        x = _cat(src, m).double().numpy()
        y32 = out32[m.target_slot][m.target_layer]
        y16 = out16[m.target_slot][m.target_layer]
        assert y32.dtype == torch.float32 and y16.dtype == torch.bfloat16 and y32.shape == (2, 5, m.d_out)
        np.testing.assert_allclose(y32.double().numpy(), _np_ref(m, x), rtol=1e-5, atol=1e-5)
        ref16 = _np_ref(m, _bf16(x), cast=_bf16)         # bf16-rounded inputs and parameters, exact arithmetic
        scale = np.abs(ref16).max()
        assert np.abs(y16.double().numpy() - ref16).max() < 3e-2 * scale


def test_per_head_vs_g1_x_mean():
    m1 = _gqa_layer(0, "k", G=1, seed=3)
    same = replace(m1, x_mean=m1.x_mean.expand(4, -1).clone())      # G = heads, identical rows
    x = _cat(_src_slots(), m1)
    for dt, tol in ((torch.float32, 1e-5), (torch.bfloat16, 2e-2)):   # one GEMM vs the per-head path: tiling only
        torch.testing.assert_close(m1.apply(x, dtype=dt), same.apply(x, dtype=dt), rtol=tol, atol=tol)
    # distinct per-head means: block g is centered by x_mean[g] only
    xm = torch.randn(4, m1.d_in, generator=_g(5))
    mh = replace(m1, x_mean=xm)
    y = mh.apply(x, dtype=torch.float32)
    for g in range(4):
        cols = slice(8 * g, 8 * (g + 1))
        np.testing.assert_allclose(y[..., cols].numpy(), ((x - xm[g]) @ m1.W[:, cols] + m1.y_mean[cols]).numpy(),
                                   rtol=1e-5, atol=1e-5)


def test_mlp_residual_is_added_and_centered_by_head0_mean():
    m = _gqa_layer(0, "v", G=4, mlp_hidden=5, seed=7)
    lin = replace(m, mlp=None)
    x = _cat(_src_slots(), m)
    got = m.apply(x, dtype=torch.float32) - lin.apply(x, dtype=torch.float32)
    xc = x - m.x_mean[0]
    want = torch.nn.functional.gelu(xc @ m.mlp.up + m.mlp.b1) @ m.mlp.down
    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


@pytest.mark.parametrize("dt_name", ["bf16", "fp32"])
def test_matches_old_per_head_apply(dt_name):
    """critic #7: the old eval apply (mapper._apply_head_maps / _apply_mlp_residual, golden from ~/kvt_ref), to float
    precision (bitwise only on the CPU that captured the golden)."""
    gd = torch.load(GOLDEN / "head_maps.pt", weights_only=True)
    dt = {"bf16": torch.bfloat16, "fp32": torch.float32}[dt_name]
    H, W, x = gd["heads"], gd["W"], gd["x"].to(dt)
    mlp = MlpResidual(up=gd["up"], b1=gd["b1"], down=gd["down"], activation="gelu_erf")
    base = dict(target_layer=0, target_slot="k", inputs=((0, "k"),), heads=H, W=W)
    cases = {"g1": SlotLayerMap(**base, x_mean=gd["x_mean"][None], y_mean=gd["y_mean"]),
             "gh": SlotLayerMap(**base, x_mean=gd["x_mean_h"], y_mean=gd["y_mean"]),
             "unc": SlotLayerMap(**base, x_mean=None, y_mean=None)}
    for name, m in cases.items():
        torch.testing.assert_close(m.apply(x, dtype=dt), gd[f"{name}_{dt_name}"], msg=name)
        if f"{name}_mlp_{dt_name}" in gd:
            torch.testing.assert_close(replace(m, mlp=mlp).apply(x, dtype=dt), gd[f"{name}_mlp_{dt_name}"],
                                       msg=name + "+mlp")


def test_multi_slot_inputs_slot_major():
    """GLM-style index: reads all band rope_k then all band latent (heads = 1, x_mean None, intercept in y_mean)."""
    g = _g(11)
    src = {"rope_k": [torch.randn(1, 4, 6, generator=g) for _ in range(3)],
           "latent": [torch.randn(1, 4, 10, generator=g) for _ in range(3)]}
    inputs = ((0, "rope_k"), (1, "rope_k"), (0, "latent"), (1, "latent"))
    m = SlotLayerMap(target_layer=1, target_slot="index", inputs=inputs, heads=1,
                     W=torch.randn(32, 7, generator=g), x_mean=None, y_mean=torch.randn(7, generator=g))
    sm = SlotMap(source=SRC_ID, receiver=TGT_ID, n_target_layers=2, layers=(m,), meta={})
    y = sm.apply(src, dtype=torch.float32)["index"]
    x = torch.cat([src["rope_k"][0], src["rope_k"][1], src["latent"][0], src["latent"][1]], -1)
    assert y[0] is None
    torch.testing.assert_close(y[1], x @ m.W + m.y_mean)


def test_missing_source_slot_raises():
    sm = _gqa_map()
    src = _src_slots()
    src["v"][1] = None
    with pytest.raises(KeyError, match="slot 'v' of layer 1"):
        sm.apply(src, dtype=torch.float32)


# ------------------------------------------------------------------------------------------------- digest
def test_digest_ignores_meta_and_tracks_every_tensor():
    sm = _gqa_map(G=4, mlp_hidden=3)
    d0 = sm.digest()
    assert len(d0) == 16 and sm.with_meta(run_key="x", provenance={"gpu": "H200"}).digest() == d0
    assert sm.with_meta(a=1).meta == {"method": "test", "a": 1}
    for i, m in enumerate(sm.layers):
        for name, t in m.tensors().items():
            t2 = t.clone()
            t2.view(-1)[i % t2.numel()] += 1e-3
            if name.startswith("mlp."):
                mlp = replace(m.mlp, **{name[4:]: t2})
                m2 = replace(m, mlp=mlp)
            else:
                m2 = replace(m, **{name: t2})
            layers = sm.layers[:i] + (m2,) + sm.layers[i + 1:]
            assert replace(sm, layers=layers).digest() != d0, (i, name)


def test_digest_tracks_structure_and_identities():
    sm = _gqa_map()
    d0 = sm.digest()
    m = sm.layers[0]
    swapped = replace(m, inputs=tuple(reversed(m.inputs)))
    assert replace(sm, layers=(swapped,) + sm.layers[1:]).digest() != d0
    assert replace(sm, receiver={**TGT_ID, "revision": "r3"}).digest() != d0
    assert replace(sm, n_target_layers=4).digest() != d0
    # dtype of the held tensors does not matter (digest is over fp32 bytes); layer order is canonical
    sm64 = replace(sm, layers=tuple(replace(x, W=x.W.double()) for x in reversed(sm.layers)))
    assert sm64.digest() == d0


# ------------------------------------------------------------------------------------------------- save / load
def test_save_load_round_trip(tmp_path):
    sm = _gqa_map(G=1, mlp_hidden=4).with_meta(provenance={"gpu": "cpu"}, curve=[[0, 1.5], [5, 1.25]])
    sm = replace(sm, layers=sm.layers[:1] + (replace(sm.layers[1], x_mean=None, y_mean=None),) + sm.layers[2:])
    path = tmp_path / "m" / "map.safetensors"
    sm.save(path)
    tensors, md = load_safetensors(path)
    assert md["format"] == FORMAT and md["digest"] == sm.digest()
    assert set(tensors) >= {"L0.k.W", "L0.k.x_mean", "L0.k.y_mean", "L0.k.mlp.up", "L0.k.mlp.b1", "L0.k.mlp.down"}
    assert "L0.v.x_mean" not in tensors and all(t.dtype == torch.float32 for t in tensors.values())
    back = SlotMap.load(path)
    assert back.digest() == sm.digest() and back.meta == {**sm.meta, "curve": [[0, 1.5], [5, 1.25]]}
    assert back.source == SRC_ID and back.n_target_layers == 3 and back.target_slots() == ("k", "v")
    for a, b in zip(sm.layers, back.layers, strict=True):
        assert a.structure() == b.structure()
        for (na, ta), (nb, tb) in zip(a.tensors().items(), b.tensors().items(), strict=True):
            assert na == nb and torch.equal(ta, tb)
    src = _src_slots()
    for dt in (torch.float32, torch.bfloat16):
        for s, lst in sm.apply(src, dtype=dt).items():
            for y, y2 in zip(lst, back.apply(src, dtype=dt)[s], strict=True):
                assert (y is None and y2 is None) or torch.equal(y, y2)


def test_load_refuses_tampered_file(tmp_path):
    sm = _gqa_map()
    path = tmp_path / "map.safetensors"
    sm.save(path)
    tensors, md = load_safetensors(path)
    tensors = {k: v.clone() for k, v in tensors.items()}
    tensors["L2.v.W"][0, 0] += 1.0
    save_safetensors_atomic(path, tensors, md)
    with pytest.raises(ValueError, match="digest"):
        SlotMap.load(path)
    del tensors["L2.v.y_mean"]
    save_safetensors_atomic(path, tensors, md)
    with pytest.raises(ValueError, match="missing"):
        SlotMap.load(path)


# ------------------------------------------------------------------------------------------------- structure
def test_layers_sorted_lookup_and_to():
    sm = _gqa_map()
    rev = replace(sm, layers=tuple(reversed(sm.layers)))
    assert [(m.target_layer, m.target_slot) for m in rev.layers] == [(0, "k"), (0, "v"), (2, "k"), (2, "v")]
    assert rev.layer(2, "v") is rev.layers[3]
    with pytest.raises(KeyError):
        sm.layer(1, "k")
    moved = sm.to("cpu")
    assert moved.digest() == sm.digest() and moved.layers[0].W.device.type == "cpu"


def test_validation():
    m = _gqa_layer(0, "k")
    with pytest.raises(ValueError, match="x_mean"):
        replace(m, x_mean=torch.zeros(3, m.d_in))
    with pytest.raises(ValueError, match="y_mean"):
        replace(m, y_mean=torch.zeros(m.d_out + 1))
    with pytest.raises(ValueError, match="heads"):
        replace(m, heads=5)
    with pytest.raises(ValueError, match="two maps"):
        SlotMap(source={}, receiver={}, n_target_layers=1, layers=(m, m), meta={})
    with pytest.raises(ValueError, match="outside"):
        SlotMap(source={}, receiver={}, n_target_layers=0, layers=(m,), meta={})
    with pytest.raises(ValueError, match="activation"):
        MlpResidual(up=torch.zeros(2, 3), b1=torch.zeros(3), down=torch.zeros(3, 2), activation="relu")
