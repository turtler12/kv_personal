"""Reduced-rank receiver targets without a map. ``ceiling``: energy dims of the receiver's own mapped slots (per slot
and per-layer joint, RoPE dims of k kept apart) over stage-1 train docs, then KL(native || native slots projected to
rank r) on a map's stage-2 held-out rows. ``predrank``: energy dims of a map's W and of its predictions.

    python scripts/lowrank_ceiling.py ceiling --pair P --ref RUN_KEY --out F [--rows 30] [--configs SPEC ...]
    python scripts/lowrank_ceiling.py predrank --pair P --ref RUN_KEY --out F [--docs 8]
SPEC: 'full' | items joined by ',': '<slot>=r' (per-slot basis), 'Jd=r' (joint over a DeltaNet layer's q_pre k_pre
v_pre a b), 'Ja=r' (joint over an attention layer's non-RoPE k + v).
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
JOINT = {"Jd": ("q_pre", "k_pre", "v_pre", "a", "b"), "Ja": ("k", "v")}
DEFAULT_CONFIGS = ["full", "k=128", "k=256", "v=256", "v=512", "q_pre=512", "k_pre=512", "v_pre=1024", "v_pre=2048",
                   "Jd=1024", "Jd=2048", "Jd=3072", "Jd=4096", "Jd=5120", "Ja=512", "Ja=1024",
                   "k=256,v=512,q_pre=1024,k_pre=1024,v_pre=2048", "k=256,v=512,Jd=2048", "Ja=1024,Jd=2048"]


def parse_cfg(spec: str) -> dict[str, int]:
    if spec in ("full", "ident"):
        return {}
    return {k: int(v) for k, v in (p.split("=") for p in spec.split(","))}


def free_dims(slot: Any) -> torch.Tensor:
    from kvt.methods.reldepth_ridge import rope_dims

    return ~rope_dims(slot)


class Bases:
    """Per (group, layer id): (slot names, free-dim masks, top eigenvectors desc [D, keep]) of the joint free-dim
    Gram; per-slot bases are their slot's diagonal block."""

    def __init__(self) -> None:
        self.joint: dict[tuple[str, int], tuple[tuple[str, ...], list[torch.Tensor], torch.Tensor]] = {}
        self.slot: dict[tuple[str, int], tuple[torch.Tensor, torch.Tensor]] = {}


def grams(tgt: Any, docs: list, cache: Any, chunk: int) -> dict[int, tuple[tuple[str, ...], torch.Tensor]]:
    """Per layer id: (slot names, fp32 Gram of all mapped slots' dims concatenated) over every token of ``docs``."""
    names_at: dict[int, tuple[str, ...]] = {}
    for s in cache.mapped_slots:
        for layer in s.layers:
            names_at[layer] = (*names_at.get(layer, ()), s.name)
    acc: dict[int, torch.Tensor] = {}
    with torch.no_grad():
        for j, d in enumerate(docs):
            ids = torch.as_tensor(list(d.ids), dtype=torch.long)[None].to(tgt.input_device)
            for piece in tgt.capture_chunks(ids, stride=1, chunk=chunk):
                for layer, names in names_at.items():
                    z = torch.cat([piece[n][layer] for n in names], -1)
                    z = z.reshape(-1, z.shape[-1]).float()
                    g = z.T @ z
                    acc[layer] = acc[layer] + g if layer in acc else g
                del piece
            ps.log(f"gram doc {j + 1}/{len(docs)}")
    return {layer: (names_at[layer], acc[layer]) for layer in acc}


def spectra(gr: dict[int, tuple[tuple[str, ...], torch.Tensor]], cache: Any, keep: int) -> tuple[dict, Bases]:
    """Energy dims per slot (all dims; free dims), per-layer joint (all mapped dims; free dims), and the bases."""
    rep: dict[str, dict[str, list]] = {"slot_all": {}, "slot_free": {}, "joint_all": {}, "joint_free": {}}
    b = Bases()
    for layer, (names, G) in sorted(gr.items()):
        G = G.double()
        G = 0.5 * (G + G.T)
        widths = [cache.slot(n).width for n in names]
        frees = [free_dims(cache.slot(n)).to(G.device) for n in names]
        offs = [sum(widths[:i]) for i in range(len(names))]
        rep["joint_all"].setdefault("+".join(names), []).append(
            {"layer": layer, "width": sum(widths), **ps.energy_dims(torch.linalg.eigvalsh(G))})
        idx = torch.cat([torch.arange(o, o + w, device=G.device)[f] for o, w, f in zip(offs, widths, frees, strict=True)])
        Gf = G[idx[:, None], idx[None, :]]
        vals, vecs = torch.linalg.eigh(Gf)
        vals, vecs = vals.flip(0), vecs.flip(1)
        rep["joint_free"].setdefault("+".join(names), []).append(
            {"layer": layer, "width": int(idx.numel()), **ps.energy_dims(vals),
             **{f"share{r}": float(vals[:r].clamp(min=0).sum() / vals.clamp(min=0).sum())
                for r in (256, 512, 1024, 2048, 3072, 4096, 5120) if r < idx.numel()}})
        grp = next((g for g, ns in JOINT.items() if set(ns) == set(names)), None)
        if grp is not None:
            b.joint[(grp, layer)] = (names, [f.cpu() for f in frees], vecs[:, :keep].float().contiguous())
        for n, o, w, f in zip(names, offs, widths, frees, strict=True):
            blk = G[o:o + w, o:o + w]
            rep["slot_all"].setdefault(n, []).append({"layer": layer, "width": w,
                                                      **ps.energy_dims(torch.linalg.eigvalsh(blk))})
            fb = blk[f][:, f]
            v2, u2 = torch.linalg.eigh(fb)
            v2, u2 = v2.flip(0), u2.flip(1)
            rep["slot_free"].setdefault(n, []).append({"layer": layer, "width": int(f.sum()), **ps.energy_dims(v2)})
            b.slot[(n, layer)] = (f.cpu(), u2[:, :min(keep, u2.shape[1])].float().contiguous())
        del G, Gf, vecs
    summ = {kind: {n: {"layers": len(v), "width": v[0]["width"],
                       **{k: round(sum(p[k] for p in v) / len(v), 1) for k in v[0] if k not in ("layer", "width")}}
                   for n, v in d.items()} for kind, d in rep.items()}
    return {"summary": summ, "layers": rep}, b


def projector(b: Bases, cfg: dict[str, int], dev: str) -> Any:
    """slots -> slots: the slots of ``cfg`` projected onto their per-slot or joint top-r basis (free dims only)."""

    def proj(z: torch.Tensor, U: torch.Tensor, r: int) -> torch.Tensor:
        u = U[:, :r]
        return (z @ u) @ u.T

    def run(slots: dict[str, list]) -> dict[str, list]:
        # host-held slots -> device (one copy per call); projected layers replace their copy in place
        out = {k: [None if x is None else x.to(dev, non_blocking=True) for x in v] for k, v in slots.items()}
        slots = out
        for key, r in cfg.items():
            if key in JOINT:
                for (grp, layer), (names, frees, U) in b.joint.items():
                    if grp != key:
                        continue
                    xs = [slots[n][layer] for n in names]
                    fs = [f.to(xs[0].device) for f in frees]
                    z = torch.cat([x.float()[..., f] for x, f in zip(xs, fs, strict=True)], -1)
                    zp = proj(z, U, r)
                    a = 0
                    for n, x, f in zip(names, xs, fs, strict=True):
                        y = x.float().clone()
                        w = int(f.sum())
                        y[..., f] = zp[..., a:a + w]
                        a += w
                        out[n][layer] = y.to(x.dtype)
                    del z, zp
            else:
                for (n, layer), (f, U) in b.slot.items():
                    if n != key:
                        continue
                    x = slots[n][layer]
                    f = f.to(x.device)
                    y = x.float().clone()
                    y[..., f] = proj(y[..., f], U, r)
                    out[n][layer] = y.to(x.dtype)
        return out

    return run


def eff_dims(cache: Any, cfg: dict[str, int]) -> int:
    """Per-token values the map must predict: the code r (+ the RoPE dims kept full) where compressed, else width."""
    tot = 0
    joint_slots = {n: g for g in cfg if g in JOINT for n in JOINT[g]}
    for s in cache.mapped_slots:
        rope = int((~free_dims(s)).sum())
        if s.name in joint_slots:
            continue
        w = min(s.width, rope + cfg[s.name]) if s.name in cfg else s.width
        tot += w * len(s.layers)
    for g in (g for g in cfg if g in JOINT):
        sl = [cache.slot(n) for n in JOINT[g]]
        rope = sum(int((~free_dims(s)).sum()) for s in sl)
        free = sum(int(free_dims(s).sum()) for s in sl)
        tot += (rope + min(cfg[g], free)) * len(sl[0].layers)
    return tot


def summary(rows: list[dict], labels: list[str], cfgs: list[dict], cache: Any, src: int | None) -> dict:
    import numpy as np

    bt = ps.boot(rows)
    out = {}
    for lab, c in zip(labels, cfgs, strict=True):
        d = eff_dims(cache, c)
        out[lab] = {"n": len(rows), "kl": bt.mean_vec(np.array([r["kl"][lab] for r in rows])).to_json(),
                    "dnll": bt.mean_vec(np.array([r["nll"][lab] - r["nll"]["native"] for r in rows])).to_json(),
                    "dims": d, "expansion": d / src if src else None}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("ceiling", "predrank", "nrmse"))
    ap.add_argument("--maps", nargs="*", default=[], help="nrmse: map run keys (the first is --ref when unset)")
    ap.add_argument("--pair", required=True)
    ap.add_argument("--ref", required=True, help="map run key: its stage-1 docs (Grams) and stage-2 held-out rows")
    ap.add_argument("--rows", type=int, default=30)
    ap.add_argument("--configs", nargs="*", default=None)
    ap.add_argument("--gram-docs", type=int, default=16)
    ap.add_argument("--chunk", type=int, default=8192)
    ap.add_argument("--docs", type=int, default=8)
    ap.add_argument("--doc-tokens", type=int, default=8192)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--w-only", action="store_true", help="predrank: the W spectra only (no models)")
    ap.add_argument("--no-w", action="store_true", help="predrank: skip the W spectra")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)

    from kvt import paths
    from kvt.config.schema import SpeedConfig
    from kvt.fit import config_context, fit_inputs, stage2_data
    from kvt.models import registry
    from kvt.models.base import Placement
    from kvt.models.registry import cache_spec

    rec = json.loads(paths.hot(paths.map_record_rel(a.pair, a.ref)).read_text())
    ctx = config_context((a.pair,))
    pair = ctx.pairs[a.pair]
    name = ps.recorded_map(ctx, a.pair, rec)
    fi = ps.with_record_answers(fit_inputs(ctx, a.pair, name), rec, False)
    tcache = cache_spec(ctx.models[pair.receiver])
    out: dict[str, Any] = {"pair": a.pair, "ref": a.ref, "mode": a.mode, "code": ps.git_sha(), "args": vars(a)}
    outp = Path(a.out)
    dev = a.device

    if a.mode == "nrmse":
        return nrmse_mode(a, ctx, pair, fi, rec, outp, out)

    if a.mode == "predrank":
        from safetensors import safe_open

        from kvt.maps import bridge

        mp = paths.hot(paths.map_file_rel(a.pair, a.ref))
        wrep: dict[str, list] = {}
        with safe_open(str(mp), framework="pt", device="cpu") as f:
            for k in ([] if a.no_w else f.keys()):
                if not k.endswith(".W"):
                    continue
                W = f.get_tensor(k).to(dev, torch.float32)
                s = torch.linalg.svdvals(W)
                slot = k.split(".")[1]
                wrep.setdefault(slot, []).append({"key": k, "shape": list(W.shape), **ps.energy_dims(s.double() ** 2)})
                del W
        out["W"] = {} if a.no_w else {sl: {"n": len(v), "shape": v[0]["shape"],
                         **{t: sum(p[t] for p in v) / len(v) for t in ("d90", "d95", "d99")}} for sl, v in wrep.items()}
        out["W_layers"] = wrep
        ps.write(outp, out)
        ps.log(json.dumps(out["W"], indent=1))
        if a.w_only:
            return 0
        loaded = ps.load_pair_models(ctx, pair, a.ref, rec["digest"], "bf16", (dev,))
        src, tgt, mapper = loaded.source, loaded.decoder, loaded.slot_map
        names_at: dict[int, tuple[str, ...]] = {}
        for sl in tgt.cache.mapped_slots:
            for layer in sl.layers:
                names_at[layer] = (*names_at.get(layer, ()), sl.name)
        docs = [tuple(d.ids[:a.doc_tokens]) for d in list(fi.docs.select)[:a.docs]]
        mom: dict[tuple[str, int], torch.Tensor] = {}
        with torch.no_grad():
            for ids in docs:
                pred = bridge.map_slots(bridge.source_slots(src, ps._ids(ids, src.input_device)), mapper,
                                        map_dtype=torch.bfloat16)
                with ps.recording(tgt):
                    nat = tgt.capture_slots(ps._ids(ids, tgt.input_device))
                for kind, sl in (("pred", pred), ("native", nat)):
                    for layer, ns in names_at.items():
                        z = torch.cat([sl[n][layer].to(dev) for n in ns], -1)
                        z = z.reshape(-1, z.shape[-1]).float()
                        mom[(kind, layer)] = mom[(kind, layer)] + z.T @ z if (kind, layer) in mom else z.T @ z
                del pred, nat
        rk: dict[str, dict[str, list]] = {}
        for (kind, layer), m in sorted(mom.items()):
            m = m.double()
            ns = names_at[layer]
            rk.setdefault(kind, {}).setdefault("+".join(ns), []).append(
                {"layer": layer, "width": int(m.shape[0]), **ps.energy_dims(torch.linalg.eigvalsh(m))})
            o = 0
            for n in ns:
                w = tgt.cache.slot(n).width
                rk[kind].setdefault(n, []).append({"layer": layer, "width": w,
                                                   **ps.energy_dims(torch.linalg.eigvalsh(m[o:o + w, o:o + w]))})
                o += w
        out["pred_rank"] = {kind: {nm: {"width": v[0]["width"], "layers": len(v),
                                        **{k: round(sum(p[k] for p in v) / len(v), 1) for k in ("d90", "d95", "d99")}}
                                   for nm, v in d.items()} for kind, d in rk.items()}
        out["pred_rank_layers"] = rk
        ps.write(outp, out)
        ps.log(json.dumps(out["pred_rank"], indent=1))
        return 0

    cfgs_s = a.configs or DEFAULT_CONFIGS
    cfgs = [parse_cfg(c) for c in cfgs_s]
    keep = max(r for c in cfgs for r in c.values())
    tgt = registry.load(ctx.models[pair.receiver], Placement((dev,)), speed=SpeedConfig())
    t0 = time.time()
    docs = list(fi.docs.train)[:a.gram_docs]
    with ps.recording(tgt):
        gr = grams(tgt, docs, tcache, a.chunk)
    rep, b = spectra(gr, tcache, keep)
    del gr
    torch.cuda.empty_cache()
    src_dims = SRC_DIMS.get(pair.source)
    out.update({"gram_docs": len(docs), "gram_tokens": sum(len(d.ids) for d in docs), "spectra": rep["summary"],
                "spectra_layers": rep["layers"], "receiver_dims": eff_dims(tcache, {}), "source_dims": src_dims,
                "gram_seconds": round(time.time() - t0, 1)})
    ps.write(outp, out)
    ps.log(json.dumps(rep["summary"], indent=1))
    if a.rows <= 0:
        return 0

    from kvt.maps import bridge
    from kvt.models.base import sdpa_no_cudnn

    data = stage2_data(fi)
    exs = list(data.heldout)[:a.rows]
    names = {s.name for s in tgt.cache.mapped_slots}
    rows: list[dict[str, Any]] = []
    labels = [",".join(f"{k}={v}" for k, v in c.items()) or "full" for c in cfgs]
    t1 = time.time()
    for j, ex in enumerate(exs):
        r_idx = [i for i, m in enumerate(ex.mask) if m]
        with torch.no_grad(), sdpa_no_cudnn():
            native = ps.native_logits(tgt, ex.prefix, ex.cont)
            with ps.recording(tgt):
                got = tgt.to_slots(tgt.prefill(ps._ids(ex.prefix, tgt.input_device), logits_to_keep=1).cache)
            slots = {k: [None if x is None else torch.empty(x.shape, dtype=x.dtype, pin_memory=True).copy_(x)
                         for x in v] for k, v in got.items() if k in names}
            del got
            torch.cuda.empty_cache()
            heads = bridge.HeadRows(slots=bridge.native_head_slots(tgt, ex.prefix[:ex.head]),
                                    length=ex.head) if ex.head else None
            row: dict[str, Any] = {"id": ex.id, "group": ex.group, "prefix": len(ex.prefix), "kl": {}, "nll": {}}
            row["nll"]["native"] = ps.mean(ps.nll_rows(native, ex.cont, r_idx))
            for lab, c in zip(labels, cfgs, strict=True):
                cache = bridge.mapped_cache(slots, projector(b, c, dev), tgt,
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
               + " ".join(f"{k}:{v:.4f}" for k, v in row["kl"].items()))
        out["rows"] = rows
        out["summary"] = summary(rows, labels, cfgs, tcache, src_dims)
        ps.write(outp, out)
    ps.log(json.dumps(out["summary"], indent=1))
    return 0


def nrmse_mode(a: Any, ctx: Any, pair: Any, fi: Any, rec: dict, outp: Path, out: dict) -> int:
    """Per map and slot: held-out NRMSE sqrt(sum (pred - native)^2 / sum native^2) on the first ``--docs`` stage-1
    select docs (first ``--doc-tokens`` tokens, every token), bf16 map, models loaded once."""
    from kvt import paths
    from kvt.maps import bridge

    keys = a.maps or [a.ref]
    recs = {k: json.loads(paths.hot(paths.map_record_rel(a.pair, k)).read_text()) for k in keys}
    loaded = ps.load_pair_models(ctx, pair, keys[0], recs[keys[0]]["digest"], "bf16", (a.device,))
    src, tgt = loaded.source, loaded.decoder
    names = {s.name for s in tgt.cache.mapped_slots}
    docs = [tuple(d.ids[:a.doc_tokens]) for d in list(fi.docs.select)[:a.docs]]
    sums: dict[str, dict[str, list[float]]] = {k: {} for k in keys}
    per_doc: dict[str, list[dict[str, list[float]]]] = {k: [] for k in keys}
    for idx, k in enumerate(keys):
        mapper = loaded.slot_map if idx == 0 else ps.bind_map(src, tgt, paths.hot(paths.map_file_rel(a.pair, k)),
                                                              recs[k]["digest"], "bf16")
        for ids in docs:
            with torch.no_grad():
                with ps.recording(tgt):
                    nat = tgt.capture_slots(ps._ids(ids, tgt.input_device))
                pred = bridge.map_slots(bridge.source_slots(src, ps._ids(ids, src.input_device)), mapper,
                                        map_dtype=torch.bfloat16)
                d: dict[str, list[float]] = {}
                for n in names:
                    e = r = 0.0
                    for x, y in zip(pred[n], nat[n], strict=True):
                        if x is None or y is None:
                            continue
                        y = y.to(x.device).float()
                        e += float(((x.float() - y) ** 2).sum())
                        r += float((y * y).sum())
                    d[n] = [e, r]
                    acc = sums[k].setdefault(n, [0.0, 0.0])
                    acc[0] += e
                    acc[1] += r
                per_doc[k].append(d)
                del nat, pred
        del mapper
        torch.cuda.empty_cache()
        ps.log(f"nrmse {k}: " + " ".join(f"{n}:{(e / r) ** 0.5:.4f}" for n, (e, r) in sorted(sums[k].items())))
    delta = ("q_pre", "k_pre", "v_pre", "a", "b")
    res = {}
    for k in keys:
        sl = {n: (e / r) ** 0.5 for n, (e, r) in sums[k].items()}
        sl["pooled"] = (sum(e for e, _ in sums[k].values()) / sum(r for _, r in sums[k].values())) ** 0.5
        sl["deltanet_pooled"] = (sum(sums[k][n][0] for n in delta) / sum(sums[k][n][1] for n in delta)) ** 0.5
        res[k] = {"map_name": recs[k]["map_name"], "nrmse": sl}
    out.update({"docs": len(docs), "doc_tokens": a.doc_tokens, "nrmse": res, "per_doc": per_doc})
    ps.write(outp, out)
    ps.log(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
