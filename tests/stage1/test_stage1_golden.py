"""The new moment fitters vs the OLD full-tensor / moment fitters on the same synthetic paired captures
(tests/golden/C-stage1/capture_old.py ran ~/kvt_ref in a separate process). Old fits formed float32 designs from bf16
captures; the new ones read fp64 moments: equal to float tolerance, layer choices exactly."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

import pytest
import torch
from safetensors.torch import load_file
from torch import Tensor

from kvt.methods.recolor import alignment_neighbourhood, recolor_solve
from kvt.methods.ridge import fit_layers, layer_scores, relative_depth_band, ridge_from_moments, top_k_layers
from kvt.methods.rwridge import WeightedHeadMoments, _local_cols, temper_weights
from kvt.models.base import CacheSpec, Slot, feature_groups, input_order, routing
from kvt.stats.base import FeatureGroup, GroupMoments
from kvt.stats.moments import MomentAccumulator

GOLD = Path(__file__).resolve().parents[1] / "golden" / "C-stage1"
T = load_file(str(GOLD / "old_stage1.safetensors"))
META = json.loads((GOLD / "old_stage1.json").read_text())
TOL = {"rtol": 1e-4, "atol": 1e-5}


def from_layer_interleaved(legacy: Mapping[str, Tensor], *, n: int, group: FeatureGroup, targets: CacheSpec,
                           slot_order: tuple[str, ...]) -> GroupMoments:
    """Convert legacy GLM layer-interleaved moments (``legacy`` = G, C, yy, ys, xs) to a new-layout
    :class:`GroupMoments`. A pure permutation / split, so fits agree exactly up to the solve.
    """
    width = group.width
    perm = []
    for si in range(len(group.slots)):
        within = sum(group.widths[:si])
        for li in range(len(group.layers)):
            start = li * width + within
            perm.extend(range(start, start + group.widths[si]))
    perm_t = torch.tensor(perm, dtype=torch.int64, device=legacy["G"].device)
    cols: dict[str, list[int]] = {s: [] for s in slot_order}
    at = 0
    for layer in range(targets.n_layers):
        for s in slot_order:
            sl = targets.slot(s)
            if layer in sl.layers:
                cols[s].extend(range(at, at + sl.width))
                at += sl.width
    if at != legacy["C"].shape[1]:
        raise ValueError(f"legacy C has {legacy['C'].shape[1]} columns, the target layout {at}")
    G = legacy["G"][perm_t[:, None], perm_t[None, :]].clone()
    C = legacy["C"][perm_t]
    idx = {s: torch.tensor(c, dtype=torch.int64, device=C.device) for s, c in cols.items()}
    return GroupMoments(group=group, n=n, G=G, xs=legacy["xs"][perm_t].clone(),
                        C={s: C[:, i].contiguous() for s, i in idx.items()},
                        ys={s: legacy["ys"][i].clone() for s, i in idx.items()},
                        yy_diag={s: legacy["yy"][i].clone() for s, i in idx.items()}, yy_block=None)


def spec(n_layers: int, w: int, heads: int) -> CacheSpec:
    layers = tuple(range(n_layers))
    return CacheSpec(n_layers=n_layers, slots=(Slot("k", w, heads, None, layers), Slot("v", w, heads, None, layers)))


SRC, TGT = spec(3, 8, 2), spec(4, 8, 2)
ROUTE = routing("gqa", "gqa", SRC, TGT)
GROUPS = feature_groups(ROUTE, SRC)


def doc_slots(b: int) -> tuple[dict, dict]:
    """Old capture [layers, batch, heads, seq, d] -> per-doc slots [1, seq, heads * d] (head-major)."""
    def conv(x: torch.Tensor) -> list[torch.Tensor]:
        return [x[layer, b].permute(1, 0, 2).reshape(1, x.shape[3], -1) for layer in range(x.shape[0])]
    return ({"k": conv(T["src_k"]), "v": conv(T["src_v"])}, {"k": conv(T["tgt_k"]), "v": conv(T["tgt_v"])})


@pytest.fixture(scope="module")
def moments():
    acc = MomentAccumulator(GROUPS, ROUTE, TGT, target_cov=True, device=torch.device("cpu"))
    for b in range(2):
        acc.add(*doc_slots(b))
    return acc.result(docs_sha="x", stride=1, n_docs=2)


def old_layer(prefix: str, t: int, kind: str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return T[f"{prefix}.{t}.{kind}.W"], T[f"{prefix}.{t}.{kind}.x_mean"], T[f"{prefix}.{t}.{kind}.y_mean"]


def test_layer_scores_match_old_probes(moments) -> None:
    scores = layer_scores(moments, ROUTE, GROUPS, SRC, TGT, lam=1e-6, slots=("k", "v"))
    for t, s, _k, _v, mean in META["scores"]:
        assert float(scores[t][s]) == pytest.approx(mean, abs=1e-5)


@pytest.mark.parametrize("k", [1, 2])
def test_topk_ridge_matches_old_full_tensor_fit(moments, k: int) -> None:
    scores = layer_scores(moments, ROUTE, GROUPS, SRC, TGT, lam=1e-6, slots=("k", "v"))
    layers = fit_layers(moments, ROUTE, GROUPS, TGT, lambda t: top_k_layers(scores[t], k), ridge_from_moments,
                        lambda s: {"lam": 0.01, "center": True, "intercept": False, "solve_dtype": "float32"})
    for lm in layers:
        assert [layer for layer, _ in lm.inputs] == META[f"topk{k}"][str(lm.target_layer)]
        W, xm, ym = old_layer(f"topk{k}", lm.target_layer, lm.target_slot)
        torch.testing.assert_close(lm.W, W, **TOL)
        torch.testing.assert_close(lm.x_mean, xm[:1], **TOL)
        torch.testing.assert_close(lm.y_mean, ym, **TOL)


@pytest.mark.parametrize("center", [False, True])
def test_reldepth_matches_old_kvlingo_base(moments, center: bool) -> None:
    layers = fit_layers(moments, ROUTE, GROUPS, TGT, lambda t: relative_depth_band(t, 3, 4, 2), ridge_from_moments,
                        lambda s: {"lam": 0.01, "center": center, "intercept": False, "solve_dtype": "float32"})
    for lm in layers:
        assert [layer for layer, _ in lm.inputs] == META[f"reldepth_c{int(center)}"][str(lm.target_layer)]
        W, xm, ym = old_layer(f"reldepth_c{int(center)}", lm.target_layer, lm.target_slot)
        torch.testing.assert_close(lm.W, W, **TOL)
        if center:
            torch.testing.assert_close(lm.x_mean, xm[:1], **TOL)
            torch.testing.assert_close(lm.y_mean, ym, **TOL)
        else:
            assert lm.x_mean is None and lm.y_mean is None
            assert not xm.any() and not ym.any()


def test_recolor_matches_old_heterofold_base(moments) -> None:
    layers = fit_layers(moments, ROUTE, GROUPS, TGT, lambda t: alignment_neighbourhood(t, 3, 4, radius=1),
                        recolor_solve, lambda s: {"jitter": 1e-6, "solve_dtype": "float32"})
    for lm in layers:
        assert [layer for layer, _ in lm.inputs] == META["recolor"][str(lm.target_layer)]
        W, xm, ym = old_layer("recolor", lm.target_layer, lm.target_slot)
        torch.testing.assert_close(lm.W, W, rtol=5e-3, atol=5e-4)
        torch.testing.assert_close(lm.x_mean, xm[:1], **TOL)
        torch.testing.assert_close(lm.y_mean, ym, **TOL)


def test_temper_weights_match_old() -> None:
    w = temper_weights(T["rw_raw"], gamma=0.5, clip_min=0.1, clip_max=10.0)
    torch.testing.assert_close(w, T["rw_weights"])


def test_rwridge_matches_old_weighted_fit(moments) -> None:
    scores = layer_scores(moments, ROUTE, GROUPS, SRC, TGT, lam=1e-6, slots=("k", "v"))
    weights = T["rw_weights"].double()
    src = [doc_slots(b) for b in range(2)]
    for t in range(4):
        band = tuple(top_k_layers(scores[t], 2))
        assert list(band) == META["rwridge"][str(t)]
        for slot in ("k", "v"):
            full = input_order((slot,), band)
            acc = WeightedHeadMoments(16, 2, 4, torch.device("cpu"))
            for b, (s, tg) in enumerate(src):
                x = torch.cat([s[sl][layer][0].double() for layer, sl in full], -1)
                acc.add(x, tg[slot][t][0].double(), weights[t, :, b * 150:(b + 1) * 150])
            W, xm, ym = acc.solve(_local_cols(full, full, {"k": 8, "v": 8}), lam=0.01, solve_dtype="float32")
            oW, oxm, oym = old_layer("rwridge", t, slot)
            torch.testing.assert_close(W, oW, **TOL)
            torch.testing.assert_close(xm, oxm, **TOL)
            torch.testing.assert_close(ym, oym, **TOL)


def test_glm_uncentered_solve_with_index_intercept_matches_old() -> None:
    """MLA routing (critic #1): keys from keys, latents from latents, index from both slot-major; the GLM index
    intercept column; the new slot-major group layout vs the old per-layer [key|value] layout."""
    src = CacheSpec(n_layers=3, slots=(Slot("rope_k", 4, 1, None, (0, 1, 2)), Slot("latent", 6, 1, None, (0, 1, 2))))
    tgt = CacheSpec(n_layers=4, slots=(Slot("rope_k", 4, 1, None, (0, 1, 2, 3)),
                                       Slot("latent", 6, 1, None, (0, 1, 2, 3)),
                                       Slot("index", 5, 1, None, (0, 2), trainable=False)))
    route = routing("mla_dsa", "mla_dsa", src, tgt)
    groups = feature_groups(route, src)
    assert [g.name for g in groups] == ["rope_k+latent"]
    acc = MomentAccumulator(groups, route, tgt, target_cov=False, device=torch.device("cpu"))
    names = {"rope_k": "key", "latent": "value", "index": "index"}
    for doc in range(2):
        s = {slot: [T[f"glm.src.{doc}.{names[slot]}.{layer}"][None] for layer in range(3)]
             for slot in ("rope_k", "latent")}
        t = {slot: [T[f"glm.tgt.{doc}.{names[slot]}.{layer}"][None] if f"glm.tgt.{doc}.{names[slot]}.{layer}" in T
                    else None for layer in range(4)] for slot in ("rope_k", "latent", "index")}
        acc.add(s, t)
    m = acc.result(docs_sha="x", stride=1, n_docs=2)
    gm = m.groups["rope_k+latent"]
    assert gm.n == 240
    legacy = from_layer_interleaved({f: T[f"glm.moments.{f}"] for f in ("G", "C", "yy", "ys", "xs")}, n=240,
                                    group=groups[0], targets=tgt, slot_order=("rope_k", "latent", "index"))
    # products: fp32-accumulated tensor-core partials (kvt.stats.moments), norm-relative; vector sums: float64
    assert float((gm.G - legacy.G).norm() / legacy.G.norm()) < 1e-6
    torch.testing.assert_close(legacy.xs, gm.xs, rtol=1e-12, atol=1e-9)
    for slot in ("rope_k", "latent", "index"):
        assert float((gm.C[slot] - legacy.C[slot]).norm() / legacy.C[slot].norm()) < 1e-6
        for name in ("ys", "yy_diag"):
            torch.testing.assert_close(getattr(legacy, name)[slot], getattr(gm, name)[slot], rtol=1e-12, atol=1e-9)
    for bias in (0, 1):
        layers = fit_layers(m, route, groups, tgt, lambda t: relative_depth_band(t, 3, 4, 2), ridge_from_moments,
                            lambda s, bias=bias: {"lam": 0.01, "center": False, "intercept": bool(bias and s == "index"),
                                                  "solve_dtype": "float32"})
        for lm in layers:
            band = META[f"glm_bias{bias}"][lm.target_layer]
            assert [layer for layer, _ in lm.inputs][:2] == band
            if lm.target_slot == "index":
                assert lm.inputs == tuple((b, "rope_k") for b in band) + tuple((b, "latent") for b in band)
            old = T[f"glm.bias{bias}.{lm.target_layer}.{names[lm.target_slot]}"]
            torch.testing.assert_close(lm.W, old, **TOL)
            if bias and lm.target_slot == "index":
                torch.testing.assert_close(lm.y_mean, T[f"glm.bias1.{lm.target_layer}.index_bias"], **TOL)
            else:
                assert lm.y_mean is None


def test_bands_and_neighbourhoods_match_old() -> None:
    for s, t, nu, bands in META["bands"]:
        assert [list(relative_depth_band(i, s, t, nu)) for i in range(t)] == bands
    for s, t, radius, nbs in META["neighborhoods"]:
        assert [list(alignment_neighbourhood(i, s, t, radius=radius)) for i in range(t)] == nbs
