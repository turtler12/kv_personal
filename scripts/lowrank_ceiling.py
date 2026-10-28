"""Reduced-rank receiver targets without a map: per mapped slot the energy dims of the receiver's own target Gram
(the stage-1 moments' ``yy_block``, the basis ``stage1.target_rank`` uses), and the ceiling KL(native || native slots
projected to rank r) on a map's stage-2 held-out rows. ``predrank``: energy dims of a map's W and its predictions.

    python scripts/lowrank_ceiling.py ceiling --pair P --ref RUN_KEY --recipe R [--rows 40] [--configs SPEC ...]
    python scripts/lowrank_ceiling.py predrank --pair P --ref RUN_KEY [--docs 8]
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import proxy_score as ps  # noqa: E402

SRC_DIMS = {"qwen3.5-4b": 214528}


def parse_cfg(spec: str) -> dict[str, int]:
    """'k=256,v=256' -> {'k': 256, 'v': 256}; 'full' -> {}."""
    if spec in ("full", "ident"):
        return {}
    return {k: int(v) for k, v in (p.split("=") for p in spec.split(","))}


def read_grams(path: Path, slots: dict[str, Any]) -> dict[str, torch.Tensor]:
    """slot -> [layers, w, w] fp64 target Gram (``yy_block``) from a stats file, read tensor by tensor."""
    from safetensors import safe_open

    out: dict[str, torch.Tensor] = {}
    with safe_open(str(path), framework="pt", device="cpu") as f:
        for k in f.keys():
            parts = k.split(".")
            if len(parts) == 3 and parts[1] == "yy_block" and parts[2] in slots and parts[2] not in out:
                out[parts[2]] = f.get_tensor(k)
    return out


def spectra(grams: dict[str, torch.Tensor], tgt_cache: Any, keep: int, device: str) -> tuple[dict, dict]:
    """(report, bases): per slot / layer energy dims (all dims, and the non-RoPE dims the basis reduces) and the top
    ``keep`` eigenvectors (float32, descending) of the non-RoPE block."""
    from kvt.methods.reldepth_ridge import rope_dims

    rep: dict[str, Any] = {}
    bases: dict[str, list[tuple[torch.Tensor, torch.Tensor]]] = {}
    for name, yy in grams.items():
        slot = tgt_cache.slot(name)
        rope = rope_dims(slot).to(device)
        free = (~rope).nonzero().squeeze(1)
        per, bl = [], []
        for i in range(yy.shape[0]):
            m = yy[i].to(device, torch.float64)
            m = 0.5 * (m + m.T)
            full = ps.energy_dims(torch.linalg.eigvalsh(m))
            vals, vecs = torch.linalg.eigh(m[free[:, None], free[None, :]])
            vals, vecs = vals.flip(0), vecs.flip(1)
            red = ps.energy_dims(vals)
            share = {f"top{r}": float(vals[:r].clamp(min=0).sum() / vals.clamp(min=0).sum())
                     for r in (32, 64, 128, 256, 512, 1024, 2048) if r < free.numel()}
            per.append({"layer": slot.layers[i], **{f"all_{k}": v for k, v in full.items()},
                        **{f"free_{k}": v for k, v in red.items()}, **share})
            bl.append((free, vecs[:, :keep].float().contiguous()))
            del m, vals, vecs
        n = len(per)
        rep[name] = {"width": slot.width, "layers": n, "rope_dims": int(rope.sum()), "free_dims": int(free.numel()),
                     **{k: sum(p[k] for p in per) / n for k in per[0] if k != "layer"}, "per_layer": per}
        bases[name] = bl
    return rep, bases


def projector(bases: dict[str, list[tuple[torch.Tensor, torch.Tensor]]], cfg: dict[str, int]) -> Any:
    """A slots -> slots callable: each slot of ``cfg`` projected onto its top-r non-RoPE basis per layer."""

    def run(slots: dict[str, list]) -> dict[str, list]:
        out = dict(slots)
        for name, r in cfg.items():
            new = []
            for x, (free, U) in zip(slots[name], bases[name], strict=True):
                if x is None:
                    new.append(None)
                    continue
                y = x.float().clone()
                u = U[:, :r]
                xf = y[..., free]
                y[..., free] = (xf @ u) @ u.T
                new.append(y.to(x.dtype))
            out[name] = new
        return out

    return run


def eff_dims(tgt_cache: Any, cfg: dict[str, int], rope: dict[str, int]) -> int:
    """Per-token values the map must predict: r (+ RoPE dims) where compressed, full width elsewhere."""
    tot = 0
    for s in tgt_cache.mapped_slots:
        w = min(s.width, rope.get(s.name, 0) + cfg[s.name]) if s.name in cfg else s.width
        tot += w * len(s.layers)
    return tot


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("ceiling", "predrank"))
    ap.add_argument("--pair", required=True)
    ap.add_argument("--ref", required=True, help="map run key whose stage-2 held-out rows are scored")
    ap.add_argument("--recipe", help="a target_rank recipe: its stats key holds yy_block")
    ap.add_argument("--rows", type=int, default=40)
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--docs", type=int, default=8)
    ap.add_argument("--doc-tokens", type=int, default=8192)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    from kvt import paths
    from kvt.config.schema import SpeedConfig
    from kvt.fit import config_context, fit_inputs, stage2_data
    from kvt.models import registry
    from kvt.models.base import Placement
    from kvt.models.chat import seq_prefix_ids
    from kvt.models.registry import cache_spec

    rec = json.loads(paths.hot(paths.map_record_rel(a.pair, a.ref)).read_text())
    ctx = config_context((a.pair,), maps=tuple(x for x in (a.recipe,) if x))
    pair = ctx.pairs[a.pair]
    name = ps.recorded_map(ctx, a.pair, rec)
    fi = ps.with_record_answers(fit_inputs(ctx, a.pair, name), rec, False)
    tcache = cache_spec(ctx.models[pair.receiver])
    out: dict[str, Any] = {"pair": a.pair, "ref": a.ref, "mode": a.mode, "code": ps.git_sha(), "args": vars(a)}
    outp = Path(a.out)
    dev = a.device

    if a.mode == "predrank":
        # energy dims of the map's W (singular values) and of its predictions on stage-1 select docs, vs native
        from safetensors import safe_open

        mp = paths.hot(paths.map_file_rel(a.pair, a.ref))
        wrep: dict[str, list] = {}
        with safe_open(str(mp), framework="pt", device="cpu") as f:
            for k in f.keys():
                if not k.endswith(".W"):
                    continue
                W = f.get_tensor(k).to(dev, torch.float32)
                s = torch.linalg.svdvals(W)
                wrep.setdefault(k, []).append({"shape": list(W.shape), **ps.energy_dims(s.double() ** 2)})
                del W
        out["W"] = wrep
        ps.write(outp, out)
        loaded = ps.load_pair_models(ctx, pair, a.ref, rec["digest"], "bf16", (dev,))
        src, tgt, mapper = loaded.source, loaded.decoder, loaded.slot_map
        names = {s.name for s in tgt.cache.mapped_slots}
        docs = [tuple(d.ids[:a.doc_tokens]) for d in list(fi.docs.select)[:a.docs]]
        mom: dict[tuple[str, str, int], torch.Tensor] = {}
        from kvt.maps import bridge

        with torch.no_grad():
            for ids in docs:
                x = ps._ids(ids, src.input_device)
                pred = bridge.map_slots(bridge.source_slots(src, x), mapper, map_dtype=torch.bfloat16)
                with ps.recording(tgt):
                    nat = tgt.capture_slots(ps._ids(ids, tgt.input_device))
                for kind, sl in (("pred", pred), ("native", nat)):
                    for nm, per in sl.items():
                        if nm not in names:
                            continue
                        for i, t in enumerate(per):
                            if t is None:
                                continue
                            f2 = t.reshape(-1, t.shape[-1]).float()
                            key = (kind, nm, i)
                            mom[key] = mom[key] + f2.T @ f2 if key in mom else f2.T @ f2
                del pred, nat
        rk: dict[str, dict[str, list]] = {}
        for (kind, nm, i), m in sorted(mom.items()):
            rk.setdefault(kind, {}).setdefault(nm, []).append({"layer": i, "width": int(m.shape[0]),
                                                               **ps.energy_dims(torch.linalg.eigvalsh(m.double()))})
        out["pred_rank"] = {kind: {nm: {"width": v[0]["width"], "layers": len(v),
                                        **{k: sum(p[k] for p in v) / len(v) for k in ("d90", "d95", "d99")}}
                                   for nm, v in d.items()} for kind, d in rk.items()}
        out["pred_rank_layers"] = rk
        ps.write(outp, out)
        ps.log(json.dumps(out["pred_rank"], indent=1))
        return 0

    # ---- ceiling
    rfi = fit_inputs(ctx, a.pair, a.recipe)
    spath = paths.hot(paths.stats_moments_rel(a.pair, rfi.stats_key))
    t0 = time.time()
    grams = read_grams(spath, {s.name: s for s in tcache.mapped_slots})
    ps.log(f"yy_block read in {time.time() - t0:.0f}s: {sorted(grams)} from {spath}")
    cfgs = [parse_cfg(c) for c in (a.configs or ["full"])]
    keep = max([2048, *(r for c in cfgs for r in c.values())])
    rep, bases = spectra(grams, tcache, keep, dev)
    del grams
    rope = {k: v["rope_dims"] for k, v in rep.items()}
    out["stats_key"] = rfi.stats_key
    out["spectra"] = {k: {kk: vv for kk, vv in v.items() if kk != "per_layer"} for k, v in rep.items()}
    out["spectra_layers"] = {k: v["per_layer"] for k, v in rep.items()}
    src_dims = SRC_DIMS.get(pair.source)
    out["receiver_dims"] = eff_dims(tcache, {}, rope)
    ps.write(outp, out)
    ps.log(json.dumps(out["spectra"], indent=1))
    if a.rows <= 0:
        return 0

    tgt = registry.load(ctx.models[pair.receiver], Placement((dev,)), speed=SpeedConfig())
    tok = ctx.tokenizer(pair.receiver)
    seq_prefix = seq_prefix_ids(ctx.models[pair.receiver], tok)
    data = stage2_data(fi)
    exs = list(data.heldout)[:a.rows]
    from kvt.maps import bridge
    from kvt.models.base import sdpa_no_cudnn

    names = {s.name for s in tgt.cache.mapped_slots}
    rows: list[dict[str, Any]] = []
    labels = [",".join(f"{k}={v}" for k, v in c.items()) or "full" for c in cfgs]
    t1 = time.time()
    for j, ex in enumerate(exs):
        r_idx = [i for i, b in enumerate(ex.mask) if b]
        with torch.no_grad(), sdpa_no_cudnn():
            native = ps.native_logits(tgt, ex.prefix, ex.cont)
            with ps.recording(tgt):
                got = tgt.to_slots(tgt.prefill(ps._ids(ex.prefix, tgt.input_device), logits_to_keep=1).cache)
            slots = {k: v for k, v in got.items() if k in names}
            del got
            heads = bridge.HeadRows(slots=bridge.native_head_slots(tgt, ex.prefix[:ex.head]),
                                    length=ex.head) if ex.head else None
            row: dict[str, Any] = {"id": ex.id, "group": ex.group, "prefix": len(ex.prefix), "kl": {}, "nll": {}}
            row["nll"]["native"] = ps.mean(ps.nll_rows(native, ex.cont, r_idx))
            for lab, c in zip(labels, cfgs, strict=True):
                cache = bridge.mapped_cache(slots, projector(bases, c), tgt,
                                            positions=torch.arange(len(ex.prefix), device=tgt.input_device),
                                            map_dtype=None, frozen=False, head=heads)
                lg = ps.cont_logits(tgt, cache, len(ex.prefix), ex.cont)
                del cache
                row["kl"][lab] = ps.kl_mean(native, lg, r_idx)
                row["nll"][lab] = ps.mean(ps.nll_rows(lg, ex.cont, r_idx))
                del lg
            del slots, native
        torch.cuda.empty_cache()
        rows.append(row)
        ps.log(f"row {j + 1}/{len(exs)} prefix {len(ex.prefix)} ({time.time() - t1:.0f}s): "
               + " ".join(f"{k} {v:.4f}" for k, v in row["kl"].items()))
        out["rows"] = rows
        out["summary"] = summary(rows, labels, cfgs, tcache, rope, src_dims)
        ps.write(outp, out)
    ps.log(json.dumps(out["summary"], indent=1))
    return 0


def summary(rows: list[dict], labels: list[str], cfgs: list[dict], tcache: Any, rope: dict, src: int | None) -> dict:
    import numpy as np

    b = ps.boot(rows)
    out = {}
    for lab, c in zip(labels, cfgs, strict=True):
        d = eff_dims(tcache, c, rope)
        out[lab] = {"n": len(rows), "kl": b.mean_vec(np.array([r["kl"][lab] for r in rows])).to_json(),
                    "dnll": b.mean_vec(np.array([r["nll"][lab] - r["nll"]["native"] for r in rows])).to_json(),
                    "dims": d, "expansion": d / src if src else None}
    return out


if __name__ == "__main__":
    sys.exit(main())
