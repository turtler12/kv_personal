"""Golden capture for tests/stage1 (agent C-stage1): runs the OLD stage-1 fitters (~/kvt_ref: kvt/layer_selection.py,
kvt/mapper.py, kvt/distill.py, kvt/moment_match.py, kvt/rwridge.py, kvt/glm5_map.py) in a separate process on small
synthetic paired captures and dumps the inputs and the old outputs next to this file. Never imported by the tests.

    cd /tmp && PYTHONPATH=/home/xiaoqingsun004/kvt_ref OMP_NUM_THREADS=4 /home/xiaoqingsun004/kvt_ref_venv/bin/python \
        /home/xiaoqingsun004/kv_cache/tests/golden/C-stage1/capture_old.py

Outputs ``old_stage1.safetensors`` (inputs + fitted tensors) and ``old_stage1.json`` (selected source layers, R^2
scores, bands and neighbourhoods). Old captures are ``[layers, batch, kv heads, seq, head_dim]``; the new code sees the
same numbers as per-doc slots ``[1, seq, kv_heads * head_dim]`` (head-major), batch = doc.
"""

from __future__ import annotations

import json
from pathlib import Path

import torch
from kvt.distill import fit_relative_depth_base
from kvt.layer_selection import relative_depth_scores, score_source_target_layer_matrix, select_top_k_source_layers
from kvt.mapper import fit_heterofold_map, fit_transfer_map, layer_alignment_neighborhood
from kvt.rwridge import RWRidgeConfig, fit_rwridge_map, temper_weights
from safetensors.torch import save_file

from kvt import glm5_map

OUT = Path(__file__).resolve().parent
IDS = dict(source_model_id="src", source_revision="r0", target_model_id="tgt", target_revision="r1")


def gqa_inputs() -> dict[str, torch.Tensor]:
    """Paired synthetic K / V captures: source 3 layers, target 4 layers, 2 KV heads x head_dim 4, 2 docs x 150."""
    g = torch.Generator().manual_seed(1234)
    ls, lt, b, h, t, d = 3, 4, 2, 2, 150, 4
    out = {}
    for kind in ("k", "v"):
        src = torch.randn(ls, b, h, t, d, generator=g) * 1.5 + 0.7
        flat = src.permute(1, 3, 0, 2, 4).reshape(b * t, ls * h * d)
        mix = torch.randn(ls * h * d, lt * h * d, generator=g) / (ls * h * d) ** 0.5
        tgt = flat @ mix + 0.3 * torch.randn(b * t, lt * h * d, generator=g) + 0.4
        tgt = tgt.reshape(b, t, lt, h, d).permute(2, 0, 3, 1, 4)
        out[f"src_{kind}"] = src.to(torch.bfloat16).contiguous()
        out[f"tgt_{kind}"] = tgt.to(torch.bfloat16).contiguous()
    return out


def heads_concat(maps, attr: str) -> torch.Tensor:
    return torch.cat([getattr(m, attr).float() for m in maps], dim=-1)


def dump_artifact(prefix: str, art, out: dict, meta: dict) -> None:
    """Per target layer: W (heads concatenated along out), x_mean per head, y_mean concatenated; source layers."""
    meta[prefix] = {}
    for lm in art.layer_maps:
        t = lm.target_layer
        meta[prefix][str(t)] = list(lm.source_layers)
        for kind, maps in (("k", lm.key_maps), ("v", lm.value_maps)):
            out[f"{prefix}.{t}.{kind}.W"] = heads_concat(maps, "weights").contiguous()
            out[f"{prefix}.{t}.{kind}.x_mean"] = torch.stack([m.x_mean.float() for m in maps]).contiguous()
            out[f"{prefix}.{t}.{kind}.y_mean"] = heads_concat(maps, "y_mean").contiguous()


def glm_inputs() -> dict[str, torch.Tensor]:
    """Synthetic MLA features (float32 holding bf16 values, as glm5_map.cache_features returns them): source 3 layers
    (key 4, value 6), target 4 layers (key 4, value 6, index 5 on layers 0 and 2), 2 docs x 120 positions."""
    g = torch.Generator().manual_seed(99)
    n_doc, t = 2, 120
    out = {}
    for doc in range(n_doc):
        xs = []
        for s in range(3):
            k = torch.randn(t, 4, generator=g) + 0.5
            v = torch.randn(t, 6, generator=g) * 0.8 - 0.2
            out[f"glm.src.{doc}.key.{s}"] = k.to(torch.bfloat16).float()
            out[f"glm.src.{doc}.value.{s}"] = v.to(torch.bfloat16).float()
            xs.append(torch.cat([out[f"glm.src.{doc}.key.{s}"], out[f"glm.src.{doc}.value.{s}"]], -1))
        x = torch.cat(xs, -1)
        g2 = torch.Generator().manual_seed(7)  # the same mixing for every doc
        for tl in range(4):
            for name, w in (("key", 4), ("value", 6), ("index", 5)):
                if name == "index" and tl % 2:
                    continue
                mix = torch.randn(x.shape[1], w, generator=g2) / x.shape[1] ** 0.5
                y = x @ mix + 0.2 * torch.randn(t, w, generator=g) + (1.5 if name == "index" else 0.0)
                out[f"glm.tgt.{doc}.{name}.{tl}"] = y.to(torch.bfloat16).float()
    return out


def main() -> None:
    torch.manual_seed(0)
    out: dict[str, torch.Tensor] = {}
    meta: dict = {}
    x = gqa_inputs()
    out.update(x)
    sk, sv, tk, tv = x["src_k"], x["src_v"], x["tgt_k"], x["tgt_v"]

    # single-source same-head R^2 scores (probe lambda 1e-6) -> top-k ridge k = 1, 2
    scores = score_source_target_layer_matrix(sk, sv, tk, tv, regularization=1e-6)
    meta["scores"] = [[s.target_layer, s.source_layer, s.key_r2, s.value_r2, s.mean_r2] for s in scores]
    for k in (1, 2):
        art = fit_transfer_map(sk, sv, tk, tv, layer_scores=scores, k=k, ridge_lambda=0.01, solve_dtype="float32",
                               **IDS)
        dump_artifact(f"topk{k}", art, out, meta)

    # KVLingo relative-depth base, uncentered and centered (nu 2)
    rd = relative_depth_scores(3, 4)
    for center in (False, True):
        art = fit_relative_depth_base(sk, sv, tk, tv, layer_scores=rd, k=2, ridge_lambda=0.01, standardize=False,
                                      center=center, **IDS)
        dump_artifact(f"reldepth_c{int(center)}", art, out, meta)

    # HeteroFold Recolor over {pi - 1, pi, pi + 1}
    art = fit_heterofold_map(sk, sv, tk, tv, radius=1, jitter=1e-6, solve_dtype="float32", **IDS)
    dump_artifact("recolor", art, out, meta)

    # retrieval-weighted ridge with tempered weights (k = 2)
    g = torch.Generator().manual_seed(5)
    raw = torch.rand(4, 2, 300, generator=g) ** 3 * 4.0
    raw[:, :, :4] = 0.0
    raw[:, :, 150:154] = 0.0
    cfg = RWRidgeConfig(gamma=0.5, clip_min=0.1, clip_max=10.0)
    weights = temper_weights(raw, cfg)
    out["rw_raw"] = raw.contiguous()
    out["rw_weights"] = weights.contiguous()
    art = fit_rwridge_map(sk, sv, tk, tv, weights, layer_scores=scores, k=2, ridge_lambda=0.01,
                          solve_dtype="float32", config=cfg, **IDS)
    dump_artifact("rwridge", art, out, meta)

    # GLM: float64 moments + uncentered relative-depth solve, index intercept off / on (nu 2)
    gi = glm_inputs()
    out.update(gi)
    acc = None
    for doc in range(2):
        src = {k: [gi[f"glm.src.{doc}.{k}.{s}"] for s in range(3)] for k in ("key", "value")}
        tgt = {k: [gi.get(f"glm.tgt.{doc}.{k}.{tl}") for tl in range(4)] for k in ("key", "value", "index")}
        if acc is None:
            dims = [(4, 6, 0 if tgt["index"][tl] is None else 5) for tl in range(4)]
            acc = glm5_map.Moments(3, (4, 6), dims, "cpu")
        acc.add(src, tgt)
    for f in ("G", "C", "yy", "ys", "xs"):
        out[f"glm.moments.{f}"] = getattr(acc, f).clone()
    for bias in (False, True):
        art = glm5_map.solve_base(acc, 2, 0.01, ids=("src", "r0", "tgt", "r1"), index_intercept=bias)
        meta[f"glm_bias{int(bias)}"] = [list(b) for b in art.source_layers]
        for name, w in art.weights.items():
            out[f"glm.bias{int(bias)}.{name}"] = w.float().contiguous()

    # bands (relative depth, ties -> lower index, closeness order) and HeteroFold neighbourhoods
    meta["bands"] = []
    for s_layers, t_layers, nu in ((28, 36, 8), (47, 78, 8), (47, 78, 16), (3, 4, 2), (26, 88, 16), (5, 5, 1),
                                   (4, 1, 2), (9, 6, 4)):
        sc = relative_depth_scores(s_layers, t_layers)
        meta["bands"].append([s_layers, t_layers, nu, [list(select_top_k_source_layers(sc, target_layer=t, k=nu))
                                                      for t in range(t_layers)]])
    meta["neighborhoods"] = []
    for s_layers, t_layers, radius in ((28, 36, 4), (3, 4, 1), (36, 28, 4), (5, 1, 2)):
        meta["neighborhoods"].append([s_layers, t_layers, radius,
                                      [list(layer_alignment_neighborhood(t, s_layers, t_layers, radius=radius))
                                       for t in range(t_layers)]])

    save_file({k: v.contiguous() for k, v in out.items()}, str(OUT / "old_stage1.safetensors"))
    (OUT / "old_stage1.json").write_text(json.dumps(meta, indent=1))
    print("wrote", OUT / "old_stage1.safetensors", sum(v.numel() * v.element_size() for v in out.values()), "bytes")


if __name__ == "__main__":
    main()
