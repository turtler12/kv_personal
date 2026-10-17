"""1015 why, ROUND 3 (refocus plan scratchpads/1015_why_refocus.md): code-special vs fidelity cliff, what stage 2
changes, and whether compounding vanishes at a good read. Outputs on LOCAL disk under OUT/round3 (default
/root/why_long/round3); maps from /dev/shm/why_long_maps or any local mapper file.

Arm specs (``name=SPEC``) -- every arm is a mapper artifact applied through the eval path (kvt.arm.bridge_cache):
  file:<path>                      a mapper file
  interp:<A>:<B>:<aK>:<aV>         per head K = aK*A + (1-aK)*B, V = aV*A + (1-aV)*B (exact output-space interpolation;
                                   both maps must use the same source layers per target layer)
  hyb:<K>:<V>                      key maps of <K>, value maps of <V> (same source layers)
  layers:<X>:<Y>:<lo>-<hi>         target layers lo..hi (inclusive) from <X>, every other layer from <Y>

Modes:
  a0       CPU. DevEval / ZebraLogic stage-1 bases: per-item F (tf_base) vs context length (bins + Spearman, CIs).
  b0       CPU. Per-layer relative Frobenius norm of (task map - task base), K vs V (the stage-2 delta).
  r2curve  GPU. Centred K/V R^2 (as why_long_output.kvrecon: RoPE-free keys, first token excluded, mean over
           items x layers x heads of the per-head R^2) of the interpolation a*A + (1-a)*B for every a, from the exact
           per-head quadratic ||(B-N) + a (A-B)||^2 (one pass); picks a_K, a_V matching target R^2s.
  tfx      GPU. Teacher-forced on 8B's own eval response (why_long_output.tf_items: first <= 2,048 tokens): per arm
           token KL(native || arm) and top-1, + native_split (numerics floor) and Bq (8B, context absent) for
           F = sum(KL - KL_split) / sum(KL_Bq - KL_split); copy flags. --kvw adds, per arm, layer and KV head, the
           uniform centred R^2 of the context K/V and the ATTENTION-WEIGHTED one: weights w_t = native 8B response
           queries' context-renormalised attention on context position t (mean over response rows and the query heads
           of the KV group; token 0 excluded); wR^2 = 1 - sum_t w_t ||dX_t||^2 / sum_t w_t ||X_t - mu||^2 (mu = the
           uniform per-head mean, as R^2).
  maptime  GPU. ms per 1k context tokens of the map apply (eval path, packed path, fused path KVT_MAP_FUSED=1) vs
           1.7B / 8B prefill.
  fusedcheck GPU. Fused map apply (kvt/map_fused.py) vs the per-head eval path on a few real contexts: K/V error and
           8B teacher-forced KL(old || fused).
  summ     CPU. Tables (cluster-bootstrap CIs) of every round-3 output present -> OUT/round3/summary.{md,json}.
  longval  GPU. LONG generic validation (selection data, never eval data): the held-out rows of generic-selfstudy v1
           (the first --n-heldout of the corpus) with 8B's natural-length policy turns at cap --cap (the fit's own
           rollouts, read from KVT_POLICY_STORE via kvt.distill.policy_store_path; --generate samples missing held-out
           rows with the fit's function / seeds / cap), laid out EXACTLY as the KVLingo chat prompt layout
           (kvt.reasoning_corpus.distill_docs + kvt.distill.mixed_thinking_requests: prompt mapped, tail + turn
           decoded, thinking on/off per row). Teacher-forced, forward only: per response position (the fit's
           positions [split, len)) KL(8B native || 8B on the mapped prompt cache, eval path bridge_cache) and the NLL
           of the realised next token under both; per row + arm -> OUT/round3/longval/<tag>/<row>.<arm>.npz.
  gendrift GPU. Own-trajectory drift on generic held-out prompts (puzzle rows + the longest code / AM-chat rows): per
           arm 8B samples its own turn on the map's cache (the fit's student-rollout path, eval sampling, cap 8192),
           then KL(native || mapped) along the own turn vs along 8B's natural turn (TF) by position bin.
  gendsum  CPU. gendrift summary: own / TF / ratio per bin (balanced rows, ratio of sums, bootstrap SE), pooled late
           1k-8k ratio, capped fraction, native p<.01 events per 1k own tokens.
  longsum  CPU. longval summary: mean KL per arm (rows weighted equally) +- SE, paired delta vs the best, by response-
           position bin 0-1k / 1-2k / 2-4k / 4k+, by thinking on/off, mapped-model NLL -> summary.{json,md}.

    python tools/why_round3.py a0
    CUDA_VISIBLE_DEVICES=0 python tools/why_round3.py r2curve --bench zebralogic --a <task base> --b <generic base>
    CUDA_VISIBLE_DEVICES=0 python tools/why_round3.py tfx --bench deveval --n 100 --tag b1 --kvw --arms tb=file:... tm=file:...
    KVT_SELFSTUDY_DIR=/root/r4/data KVT_POLICY_STORE=/root/r4/policy_store python tools/why_round3.py longval \
        --cap 16384 --max-len 24576 --tag g16k --arms G4=file:/root/r4/maps/G4.safetensors G2n8=file:...
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from why_long_output import (MAP_DIR, OUT, Models, attend, bridged, copy_flags, native_prefix, queries,  # noqa: E402
                             run_full, run_tail, tf_items, token_metrics)

R3 = OUT / "round3"
ALL_LAYERS = tuple(range(36))


# ============================================================================================ synthetic artifacts
def _load(path: str, device: str = "cpu") -> Any:
    from kvt.mapper import load_mapper_artifact

    return load_mapper_artifact(path, device=device)


def _check_pair(a: Any, b: Any) -> None:
    if len(a.layer_maps) != len(b.layer_maps):
        raise ValueError("maps differ in layer count")
    for la, lb in zip(a.layer_maps, b.layer_maps):
        if la.target_layer != lb.target_layer or tuple(la.source_layers) != tuple(lb.source_layers):
            raise ValueError(f"target layer {la.target_layer}: source layers differ {la.source_layers} vs "
                             f"{lb.source_layers}")
        if la.key_mlp is not None or la.value_mlp is not None or lb.key_mlp is not None or lb.value_mlp is not None:
            raise ValueError("non-linear residual maps are not supported here")


def _interp_head(ha: Any, hb: Any, a: float) -> Any:
    """Head map whose output is exactly a * ha(x) + (1 - a) * hb(x): weights aWa + (1-a)Wb, x_mean 0,
    y_mean = a (ya - xa Wa) + (1 - a)(yb - xb Wb)."""
    import torch

    Wa, Wb = torch.as_tensor(ha.weights).double(), torch.as_tensor(hb.weights).double()
    xa, xb = torch.as_tensor(ha.x_mean).double(), torch.as_tensor(hb.x_mean).double()
    ya, yb = torch.as_tensor(ha.y_mean).double(), torch.as_tensor(hb.y_mean).double()
    W = a * Wa + (1 - a) * Wb
    y = a * (ya - xa @ Wa) + (1 - a) * (yb - xb @ Wb)
    dt = torch.as_tensor(ha.weights).dtype
    return dataclasses.replace(ha, weights=W.to(dt), x_mean=torch.zeros_like(xa).to(dt), y_mean=y.to(dt))


def synth(spec: str, device: str) -> Any:
    """Mapper artifact of an arm spec (module docstring)."""
    kind, _, rest = spec.partition(":")
    if kind == "file":
        return _load(rest, device)
    parts = rest.split(":")
    if kind == "interp":
        pa, pb, ak, av = parts[0], parts[1], float(parts[2]), float(parts[3])
        A, B = _load(pa), _load(pb)
        _check_pair(A, B)
        layers = tuple(dataclasses.replace(
            la, key_maps=tuple(_interp_head(x, y, ak) for x, y in zip(la.key_maps, lb.key_maps)),
            value_maps=tuple(_interp_head(x, y, av) for x, y in zip(la.value_maps, lb.value_maps)))
            for la, lb in zip(A.layer_maps, B.layer_maps))
    elif kind == "hyb":
        A, B = _load(parts[0]), _load(parts[1])
        _check_pair(A, B)
        layers = tuple(dataclasses.replace(la, value_maps=lb.value_maps) for la, lb in zip(A.layer_maps, B.layer_maps))
    elif kind == "layers":
        A, B = _load(parts[0]), _load(parts[1])
        _check_pair(A, B)
        lo, hi = (int(x) for x in parts[2].split("-"))
        layers = tuple(la if lo <= la.target_layer <= hi else lb for la, lb in zip(A.layer_maps, B.layer_maps))
    else:
        raise ValueError(f"unknown arm spec {spec}")
    art = dataclasses.replace(A, layer_maps=layers, metadata={**A.metadata, "round3_spec": spec})
    return _to_device(art, device)


def _to_device(art: Any, device: str) -> Any:
    import torch

    def mv(h: Any) -> Any:
        return dataclasses.replace(h, **{f: torch.as_tensor(getattr(h, f)).to(device) for f in
                                         ("weights", "x_mean", "y_mean")})

    return dataclasses.replace(art, layer_maps=tuple(
        dataclasses.replace(l, key_maps=tuple(mv(h) for h in l.key_maps), value_maps=tuple(mv(h) for h in l.value_maps))
        for l in art.layer_maps))


def parse_arms(specs: list[str]) -> dict[str, str]:
    out = {}
    for s in specs:
        name, _, spec = s.partition("=")
        if not spec or name in out:
            raise ValueError(f"bad arm {s}")
        out[name] = spec
    return out


# ============================================================================================ K/V metrics
def strip(m: Models, cache: list, split: int) -> list[tuple[Any, Any]]:
    """Context K (RoPE-free) / V per layer, [Hk, split-1, d] float, token 0 (the attention sink) dropped."""
    import torch

    pos = torch.arange(split, device=m.device)
    return [(m.trope.strip_keys(k[:, :, :split].to(m.device), pos)[0, :, 1:].float(),
             v[:, :, :split].to(m.device)[0, :, 1:].float()) for k, v in cache]


def r2_pair(M: Any, N: Any, w: Any | None) -> tuple[Any, Any]:
    """Per head: uniform centred R^2 and (w given: [H, T] summing to 1 per head) the attention-weighted one."""
    mu = N.mean(1, keepdim=True)
    e = (M - N).square().sum(-1)  # [H, T]
    d = (N - mu).square().sum(-1)
    r2u = 1 - e.sum(1) / d.sum(1)
    r2w = (1 - (w * e).sum(1) / (w * d).sum(1)) if w is not None else None
    return r2u, r2w


def native_read_weights(m: Models, ncap: dict, nK: list, qpos: Any, split: int, layers: tuple[int, ...]) -> dict:
    """Per layer: [Hk, split-1] mean context-renormalised attention of 8B's response queries (token 0 excluded,
    renormalised to sum 1 per KV head)."""
    import torch

    out = {}
    for l in layers:
        q = queries(m.B.model.layers[l].self_attn, ncap[l]["h"], ncap[l]["cos"], ncap[l]["sin"])
        K = nK[l]
        hk = K.shape[0]
        acc = torch.zeros(hk, split, device=m.device)
        for s in range(0, len(qpos), 128):
            e = min(len(qpos), s + 128)
            p, _ = attend(q[s:e], K, K, qpos[s:e])  # only the probabilities are used (K stands in for V)
            pc = p[..., :split]
            pc = pc / pc.sum(-1, keepdim=True).clamp_min(1e-30)
            acc += pc.reshape(e - s, hk, -1, split).sum((0, 2))
            del p, pc
        w = acc[:, 1:]
        out[l] = w / w.sum(1, keepdim=True).clamp_min(1e-30)
    return out


# ============================================================================================ tfx
def tfx(args: argparse.Namespace) -> None:
    import torch

    from kvt import reason as R

    m = Models(args.device)
    arms = parse_arms(args.arms)
    arts = {n: synth(s, args.device) for n, s in arms.items()}
    od = R3 / args.tag / args.bench
    od.mkdir(parents=True, exist_ok=True)
    items, info = tf_items(m, args.bench, args.n)
    meta = {"info": info, "arms": arms, "digests": {n: a.digest() for n, a in arts.items()}, "kvw": args.kvw}
    mp = od / "info.json"
    if mp.exists():
        old = json.loads(mp.read_text())
        if old["arms"] != arms:
            raise ValueError(f"{od}: arms differ from the existing run {old['arms']}")
    mp.write_text(json.dumps(meta, indent=1))
    todo = items[:args.smoke] if args.smoke else items
    for j, (ti, _letters, it) in enumerate(todo):
        path = od / f"{j:03d}.npz"
        if path.exists() and not args.smoke:
            continue
        t0 = time.time()
        dev = m.device
        ids = list(ti.ids)
        split, q_len, t_len = ti.split, ti.q_len, ti.t_len
        cont = len(ids) - split
        rows = slice(q_len - 1, q_len - 1 + t_len)
        qpos = torch.arange(split + q_len - 1, split + q_len - 1 + t_len, device=dev)
        arr: dict[str, Any] = {}
        # teacher logits exactly as why_long_output.tf_item (use_cache=False)
        logits = m.B(input_ids=torch.tensor([ids], device=dev), use_cache=False, logits_to_keep=cont).logits[0]
        t_logp = torch.log_softmax(logits[rows].float(), dim=-1)
        del logits
        toks = torch.tensor(ids[split + q_len:split + q_len + t_len], device=dev)
        fl = copy_flags(ids, split, split + q_len, alt=t_logp.argmax(-1).tolist())
        for k in ("ctx", "self", "lookup"):
            arr[f"flag_{k}"] = np.asarray(fl[k][:t_len], dtype=bool)
        arr["native_entropy"] = -(t_logp.exp() * t_logp).sum(-1)
        wts = nat = None
        if args.kvw:
            _, ncache, ncap = run_full(m.B, ids, cont, cap=(ALL_LAYERS, qpos, 0))
            nK = [k[0] for k, _ in ncache]
            wts = native_read_weights(m, ncap, nK, qpos, split, ALL_LAYERS)
            del ncap, nK
            nat = strip(m, [(k, v) for k, v in ncache], split)
            del ncache
            torch.cuda.empty_cache()
        pref = native_prefix(m, ids[:split])
        slog, _, _ = run_tail(m.B, ids[split:], pref)
        arr["native_split.kl"] = token_metrics(t_logp, slog[rows], toks)["kl"]
        del slog, pref
        for name, art in arts.items():
            pref = bridged(m, art, ids[:split])
            slog, _, _ = run_tail(m.B, ids[split:], pref)
            for k, v in token_metrics(t_logp, slog[rows], toks).items():
                if k != "p_tok":
                    arr[f"{name}.{k}"] = v
            del slog
            if args.kvw:
                mapped = strip(m, pref, split)
                res = {f"{kind}_{w}": [] for kind in ("k", "v") for w in ("r2u", "r2w")}
                for l in ALL_LAYERS:
                    for kind, idx in (("k", 0), ("v", 1)):
                        u, w = r2_pair(mapped[l][idx], nat[l][idx], wts[l])
                        res[f"{kind}_r2u"].append(u)
                        res[f"{kind}_r2w"].append(w)
                for k, v in res.items():
                    arr[f"{name}.{k}"] = torch.stack(v)  # [layers, heads]
                del mapped
            del pref
            torch.cuda.empty_cache()
        q_ids, _ = R.build_ids(m.tok, it, with_context=False, thinking=R.REASON_BENCHES[args.bench].thinking)
        qlog, _, _ = run_full(m.B, list(q_ids) + ids[split + q_len:], t_len + 1)
        arr["Bq.kl"] = token_metrics(t_logp, qlog[:t_len], toks)["kl"]
        del qlog, nat, wts
        out = {k: (v.detach().float().cpu().numpy() if hasattr(v, "detach") else v) for k, v in arr.items()}
        np.savez_compressed(path, **out)
        rec = {"id": ti.id, "split": split, "q_len": q_len, "t_len": t_len, "seconds": round(time.time() - t0, 1)}
        (od / f"{j:03d}.json").write_text(json.dumps(rec))
        msg = " ".join(f"{n} {out[f'{n}.kl'].mean():.3f}" for n in ["native_split", *arts, "Bq"])
        if args.kvw:
            msg += " | K r2u/r2w " + " ".join(f"{n} {out[f'{n}.k_r2u'].mean():.2f}/{out[f'{n}.k_r2w'].mean():.2f}"
                                             for n in arts)
        print(f"[tfx] {args.tag} {args.bench} {j} T={split} t={t_len}: {msg} | {rec['seconds']}s "
              f"peak {torch.cuda.max_memory_allocated() / 1e9:.0f} GB", flush=True)
        torch.cuda.empty_cache()


# ============================================================================================ r2curve
def r2curve(args: argparse.Namespace) -> None:
    """Exact per-head quadratic of the interpolation error (see module docstring), on the kvrecon items."""
    import torch

    from kvt import reason as R
    from kvt import reason_benches  # noqa: F401
    from why_long_output import bench_items

    m = Models(args.device)
    A, B = _load(args.a, args.device), _load(args.b, args.device)
    _check_pair(A, B)
    b = R.REASON_BENCHES[args.bench]
    od = R3 / "r2curve" / args.bench
    od.mkdir(parents=True, exist_ok=True)
    for j, it in enumerate(bench_items(args.bench, args.n)):
        path = od / f"{j:03d}.npz"
        if path.exists():
            continue
        ids, split = R.build_ids(m.tok, it, thinking=b.thinking)
        ctx = ids[:split]
        nat = strip(m, native_prefix(m, ctx), split)
        ma = strip(m, bridged(m, A, ctx), split)
        mb = strip(m, bridged(m, B, ctx), split)
        out = {}
        for kind, idx in (("k", 0), ("v", 1)):
            eb, c, d, den = [], [], [], []
            for l in range(len(nat)):
                N, Ma, Mb = nat[l][idx], ma[l][idx], mb[l][idx]
                rb, dd = Mb - N, Ma - Mb
                eb.append(rb.square().sum((1, 2)))
                c.append((rb * dd).sum((1, 2)))
                d.append(dd.square().sum((1, 2)))
                den.append((N - N.mean(1, keepdim=True)).square().sum((1, 2)))
            for nm, v in (("eb", eb), ("c", c), ("d", d), ("den", den)):
                out[f"{kind}_{nm}"] = torch.stack(v).double().cpu().numpy()  # [layers, heads]
        np.savez_compressed(path, **out)
        r0 = {k: float(np.mean(1 - out[f"{k}_eb"] / out[f"{k}_den"])) for k in "kv"}
        r1 = {k: float(np.mean(1 - (out[f"{k}_eb"] + 2 * out[f"{k}_c"] + out[f"{k}_d"]) / out[f"{k}_den"]))
              for k in "kv"}
        print(f"[r2curve] {args.bench} {j} T={split}: a=0 K {r0['k']:.3f} V {r0['v']:.3f} | a=1 K {r1['k']:.3f} "
              f"V {r1['v']:.3f}", flush=True)
        del nat, ma, mb
        torch.cuda.empty_cache()
    pick(args.bench, args.target_k, args.target_v)


def r2_of(z: list[dict], kind: str, a: float) -> float:
    return float(np.mean([np.mean(1 - (x[f"{kind}_eb"] + 2 * a * x[f"{kind}_c"] + a * a * x[f"{kind}_d"])
                                  / x[f"{kind}_den"]) for x in z]))


def pick(bench: str, tk: float, tv: float) -> dict:
    od = R3 / "r2curve" / bench
    z = []
    for p in sorted(od.glob("[0-9][0-9][0-9].npz")):
        with np.load(p) as f:
            z.append({k: f[k] for k in f.files})
    grid = np.round(np.linspace(0, 1, 201), 3)
    curve = {k: [r2_of(z, k, a) for a in grid] for k in "kv"}
    res = {"n": len(z), "grid": grid.tolist(), "curve": curve}
    for k, t in (("k", tk), ("v", tv)):
        i = int(np.argmin(np.abs(np.array(curve[k]) - t)))
        res[f"a_{k}"] = float(grid[i])
        res[f"r2_{k}_at_pick"] = curve[k][i]
    (od / "pick.json").write_text(json.dumps(res))
    print(f"[r2curve] n {len(z)}: a=0 K {curve['k'][0]:.3f} V {curve['v'][0]:.3f}; a=1 K {curve['k'][-1]:.3f} "
          f"V {curve['v'][-1]:.3f}; pick a_K {res['a_k']} (R2 {res['r2_k_at_pick']:.3f}) a_V {res['a_v']} "
          f"(R2 {res['r2_v_at_pick']:.3f})", flush=True)
    return res


# ============================================================================================ CPU: a0, b0
def a0(args: argparse.Namespace) -> dict:
    from why_long_summary import _weights, boot_stat, cluster_map, load_tf

    out: dict[str, Any] = {}
    for bench in ("deveval", "zebralogic"):
        recs, arrs = load_tf(bench, "tf_base")
        frec, farr = load_tf(bench)
        fid = {r["id"]: a for r, a in zip(frec, farr)}
        keep = [i for i, r in enumerate(recs) if r["id"] in fid]
        recs, arrs = [recs[i] for i in keep], [arrs[i] for i in keep]
        full = [fid[r["id"]] for r in recs]
        cm = cluster_map(bench)
        L = np.array([r["split"] for r in recs], float)
        res: dict[str, Any] = {"n": len(recs), "ctx_len": {"min": float(L.min()), "median": float(np.median(L)),
                                                           "max": float(L.max())}}
        den = np.array([(f["Bq.kl"] - f["native_split.kl"]).sum() for f in full])
        for lab, src in (("task_base", arrs), ("generic_base", arrs), ("task", full), ("reason_nat4k", full)):
            num = np.array([(a[f"{lab}.kl"] - f["native_split.kl"]).sum() for a, f in zip(src, full)])
            Fi = num / den
            edges = np.quantile(L, [0, 1 / 3, 2 / 3, 1]) if bench == "deveval" else None
            r: dict[str, Any] = {"spearman_F_len": _spear(L, Fi)}
            if edges is not None:
                bins = np.clip(np.searchsorted(edges, L, side="right") - 1, 0, 2)
                for bi in range(3):
                    sel = bins == bi
                    ids = [recs[i]["id"] for i in np.nonzero(sel)[0]]
                    W = _weights([cm[x] for x in ids])
                    nn, dd = num[sel], den[sel]
                    r[f"tercile{bi}"] = {"len": [float(L[sel].min()), float(L[sel].max())], "n": int(sel.sum()),
                                         "n_clusters": len({cm[x] for x in ids}),
                                         "F": boot_stat(lambda w, a=nn, b=dd: float((w * a).sum() / (w * b).sum()),
                                                        W, int(sel.sum()))}
            res[lab] = r
        out[bench] = res
    return out


def _spear(x: np.ndarray, y: np.ndarray) -> float:
    rx, ry = np.argsort(np.argsort(x)), np.argsort(np.argsort(y))
    return float(np.corrcoef(rx, ry)[0, 1])


def b0(args: argparse.Namespace) -> dict:
    """||W_map - W_base||_F / ||W_base||_F per target layer, K vs V (+ the y_mean shift), per bench."""
    import torch

    maps = json.loads((OUT / "maps.json").read_text())
    out = {}
    for bench, rc in (("deveval", "rc-90962817986b"), ("zebralogic", "rc-d20f4e599ee7")):
        M, Bs = _load(maps[rc]["local"]), _load(maps[f"base:{rc}"]["local"])
        _check_pair(M, Bs)
        res: dict[str, list] = {"k": [], "v": [], "k_abs": [], "v_abs": []}
        for lm, lb in zip(M.layer_maps, Bs.layer_maps):
            for kind, hm, hb in (("k", lm.key_maps, lb.key_maps), ("v", lm.value_maps, lb.value_maps)):
                dW = sum(float((torch.as_tensor(a.weights).double() - torch.as_tensor(b.weights).double()).square()
                               .sum()) for a, b in zip(hm, hb))
                W = sum(float(torch.as_tensor(b.weights).double().square().sum()) for b in hb)
                res[kind].append((dW / W) ** 0.5)
                res[f"{kind}_abs"].append(dW ** 0.5)
        out[bench] = res
    return out


# ============================================================================================ summaries
def load_dir(d: Path) -> tuple[list[dict], list[dict]]:
    recs, arrs = [], []
    for p in sorted(d.glob("[0-9][0-9][0-9].npz")):
        recs.append(json.loads(p.with_suffix(".json").read_text()))
        with np.load(p) as z:
            arrs.append({k: z[k] for k in z.files})
    return recs, arrs


def tfx_summary(tag: str, bench: str, ref: str | None, pairs: list[tuple[str, str]],
                share: list[tuple[str, str, str]]) -> dict:
    """Per arm: KL, top-1, F (all / ctx-copy / other tokens), K/V uniform + attention-weighted R^2; paired
    differences in KL (a - b) and gain shares (F_lo -> arm) / (F_lo -> F_hi)."""
    from why_long_summary import _weights, boot_stat, cluster_map

    od = R3 / tag / bench
    recs, arrs = load_dir(od)
    if not recs:
        return {}
    info = json.loads((od / "info.json").read_text())
    cm = cluster_map(bench)
    W = _weights([cm[r["id"]] for r in recs])
    n = len(recs)
    out: dict[str, Any] = {"n_items": n, "n_clusters": len({cm[r["id"]] for r in recs}), "arms": info["arms"]}
    tok = np.array([len(a["Bq.kl"]) for a in arrs], float)
    den = np.array([(a["Bq.kl"] - a["native_split.kl"]).sum() for a in arrs])
    for lab in ["native_split", *info["arms"], "Bq"]:
        row: dict[str, Any] = {}
        kl = np.array([a[f"{lab}.kl"].sum() for a in arrs])
        row["kl"] = boot_stat(lambda w, x=kl: float((w * x).sum() / (w * tok).sum()), W, n)
        if lab in info["arms"]:
            row["top1"] = boot_stat(lambda w, x=np.array([a[f"{lab}.top1"].sum() for a in arrs], float):
                                    float((w * x).sum() / (w * tok).sum()), W, n)
            num = np.array([(a[f"{lab}.kl"] - a["native_split.kl"]).sum() for a in arrs])
            row["F"] = boot_stat(lambda w, a_=num: float((w * a_).sum() / (w * den).sum()), W, n)
            for cname in ("ctx_copy", "other"):
                msk = [a["flag_ctx"] if cname == "ctx_copy" else (~a["flag_ctx"] & ~a["flag_self"]) for a in arrs]
                nu = np.array([(a[f"{lab}.kl"] - a["native_split.kl"])[x].sum() for a, x in zip(arrs, msk)])
                de = np.array([(a["Bq.kl"] - a["native_split.kl"])[x].sum() for a, x in zip(arrs, msk)])
                row[f"F_{cname}"] = boot_stat(lambda w, a_=nu, b_=de: float((w * a_).sum() / (w * b_).sum()), W, n)
            if f"{lab}.k_r2u" in arrs[0]:
                for k in ("k_r2u", "k_r2w", "v_r2u", "v_r2w"):
                    x = np.array([a[f"{lab}.{k}"].mean() for a in arrs])
                    row[k] = boot_stat(lambda w, x_=x: float((w * x_).sum() / w.sum()), W, n)
                    row[f"{k}_layers"] = np.mean([a[f"{lab}.{k}"].mean(1) for a in arrs], 0).round(4).tolist()
        out[lab] = row
    for a_, b_ in pairs:
        if a_ in info["arms"] and b_ in info["arms"]:
            d = np.array([(x[f"{a_}.kl"] - x[f"{b_}.kl"]).sum() for x in arrs])
            out[f"d_kl:{a_}-{b_}"] = boot_stat(lambda w, d_=d: float((w * d_).sum() / (w * tok).sum()), W, n)
    for lo, arm, hi in share:
        if all(x in info["arms"] for x in (lo, arm, hi)):
            l_ = np.array([x[f"{lo}.kl"].sum() for x in arrs])
            m_ = np.array([x[f"{arm}.kl"].sum() for x in arrs])
            h_ = np.array([x[f"{hi}.kl"].sum() for x in arrs])
            out[f"share:{lo}->{arm}/{hi}"] = boot_stat(
                lambda w, l=l_, m=m_, h=h_: float((w * (l - m)).sum() / (w * (l - h)).sum()), W, n)
    return out


def readout_summary(sub: str, bench: str = "zebralogic", n: int = 0) -> dict:
    """Own-trajectory / teacher-forced KL ratio by position (balanced bins, as why_long_p0) + F proxy
    sum(KL_tf) / sum(KL_Bq) (the split floor ~.001 is ignored), per readout arm."""
    from why_long_summary import POS_BINS, _weights, boot_stat, cluster_map

    from kvt import reason as R
    from kvt import reason_benches  # noqa: F401

    d = OUT / "readout" / bench / sub
    arrs, ids = [], []
    items = R.REASON_BENCHES[bench].load()
    for p in sorted(d.glob("[0-9][0-9][0-9].npz")):
        if n and int(p.stem) >= n:
            continue
        with np.load(p) as z:
            arrs.append({k: z[k] for k in z.files})
        ids.append(items[int(p.stem)].id)
    if not arrs:
        return {}
    cm = cluster_map(bench)
    arms = sorted({k.split(".")[0] for k in arrs[0] if k.endswith(".tf_kl") and not k.startswith("Bq")})
    out: dict[str, Any] = {"n_items": len(arrs)}
    for arm in arms:
        sel = [i for i, a in enumerate(arrs) if f"{arm}.own_kl" in a]
        W = _weights([cm[ids[i]] for i in sel])
        A = [arrs[i] for i in sel]
        r: dict[str, Any] = {"n": len(sel)}
        tfk = np.array([a[f"{arm}.tf_kl"].sum() for a in A])
        bq = np.array([a["Bq.tf_kl"].sum() for a in A])
        r["F_proxy"] = boot_stat(lambda w, a_=tfk, b_=bq: float((w * a_).sum() / (w * b_).sum()), W, len(sel))
        for lo, hi in POS_BINS:
            on_n = np.array([a[f"{arm}.own_kl"][lo:hi].sum() for a in A])
            on_d = np.array([len(a[f"{arm}.own_kl"][lo:hi]) for a in A], float)
            tf_n = np.array([a[f"{arm}.tf_kl"][lo:hi].sum() for a in A])
            tf_d = np.array([len(a[f"{arm}.tf_kl"][lo:hi]) for a in A], float)
            both = (on_d > 0) & (tf_d > 0)
            if both.sum() < 5:
                continue
            Wb = W * both

            def rat(w: np.ndarray, a=on_n, b=on_d, c=tf_n, e=tf_d) -> float:
                return float(((w * a).sum() / (w * b).sum()) / ((w * c).sum() / (w * e).sum()))

            hz_on = np.array([(a[f"{arm}.own_natp"][lo:hi] < 0.01).sum() for a in A], float)
            r[f"pos{lo}"] = {"n": int(both.sum()), "own": float(on_n[both].sum() / on_d[both].sum()),
                             "tf": float(tf_n[both].sum() / tf_d[both].sum()), "ratio": boot_stat(rat, Wb, len(sel)),
                             "own_events_per_1k": float(1000 * hz_on[both].sum() / on_d[both].sum())}
        out[arm] = r
    return out


def proxy(args: argparse.Namespace) -> None:
    """Round-4 proxy table per arm name: tfx F on ZebraLogic 50 / DevEval 100 vs rc-3ba4 in the same pass (paired KL
    difference), late (1-2k) own/TF ratio on the first 50 ZebraLogic items vs rc-3ba4's on the same items."""
    from why_long_summary import fmt

    ref = readout_summary("taskbase-task-rc3ba4", n=50).get("rc3ba4", {})
    L = ["| arm | ZebraLogic-50 F (arm / rc-3ba4) | ΔKL arm − rc-3ba4 | DevEval-100 F (arm / rc-3ba4) | ΔKL | "
         "K/V R² DevEval (arm) | late own/TF ratio, first 50 (arm / rc-3ba4) |", "|---|---|---|---|---|---|---|"]
    for name in args.names:
        cells = []
        for bench in ("zebralogic", "deveval"):
            r = tfx_summary(f"px_{name}", bench, None, [(name, "g3ba4")], [])
            if not r:
                cells += ["–", "–"]
                continue
            cells.append(f"{fmt(r[name]['F'])} / {r['g3ba4']['F']['est']:.3f}")
            cells.append(fmt(r[f"d_kl:{name}-g3ba4"]))
            if bench == "deveval" and "k_r2u" in r[name]:
                kv = f"{r[name]['k_r2u']['est']:.2f} / {r[name]['v_r2u']['est']:.2f}"
        ro = readout_summary(name, n=50).get(name, {}) if (OUT / "readout" / "zebralogic" / name).exists() else {}
        late = fmt(ro["pos1024"]["ratio"], 2) if "pos1024" in ro else "–"
        lref = fmt(ref["pos1024"]["ratio"], 2) if "pos1024" in ref else "–"
        L.append(f"| {name} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} | {locals().get('kv', '–')} | "
                 f"{late} / {lref} |")
    print("\n".join(L))


def summ(args: argparse.Namespace) -> None:
    from why_long_summary import fmt

    S: dict[str, Any] = {}
    L: list[str] = []
    if (OUT / "tf_base").exists():
        S["a0"] = a0(args)
        L.append("## a0: stage-1 base F vs context length (tf_base items)\n")
        for bench, res in S["a0"].items():
            L.append(f"{bench}: n {res['n']}, context tokens {res['ctx_len']}")
            for lab in ("task_base", "generic_base", "task", "reason_nat4k"):
                r = res[lab]
                ter = " ".join(f"T{i} {r[f'tercile{i}']['len']} n{r[f'tercile{i}']['n']}/{r[f'tercile{i}']['n_clusters']}c "
                               f"F {fmt(r[f'tercile{i}']['F'])}" for i in range(3) if f"tercile{i}" in r)
                L.append(f"- {lab}: Spearman(F, len) {r['spearman_F_len']:.2f} {ter}")
            L.append("")
    try:
        S["b0"] = b0(args)
        L.append("## b0: stage-2 delta ||W_map - W_base|| / ||W_base|| per layer\n")
        for bench, r in S["b0"].items():
            L.append(f"{bench}: K mean {np.mean(r['k']):.3f} V mean {np.mean(r['v']):.3f}; K by thirds "
                     f"{[round(float(np.mean(r['k'][i:i + 12])), 3) for i in (0, 12, 24)]} V by thirds "
                     f"{[round(float(np.mean(r['v'][i:i + 12])), 3) for i in (0, 12, 24)]}")
        L.append("")
    except FileNotFoundError as e:
        L.append(f"b0 skipped: {e}")
    rd = OUT / "readout" / "zebralogic"
    if rd.exists():
        S["d1"] = {}
        L.append("## d1: own-trajectory / teacher-forced KL ratio (ZebraLogic, readout)\n")
        L.append("| arm | n | F proxy | 0–64 | 64–256 | 256–1k | 1k–2k (own / tf) | own p<.01 events/1k at 1k–2k |")
        L.append("|---|---|---|---|---|---|---|---|")
        for sub in sorted(p.name for p in rd.iterdir() if p.is_dir()):
            res = readout_summary(sub)
            S["d1"][sub] = res
            for arm, r in res.items():
                if arm == "n_items":
                    continue
                cells = [fmt(r[f"pos{lo}"]["ratio"], 2) if f"pos{lo}" in r else "–" for lo in (0, 64, 256, 1024)]
                late = r.get("pos1024", {})
                L.append(f"| {sub}/{arm} | {r['n']} | {fmt(r['F_proxy'])} | " + " | ".join(cells[:3]) +
                         f" | {cells[3]} ({late.get('own', float('nan')):.3f} / {late.get('tf', float('nan')):.3f})"
                         f" | {late.get('own_events_per_1k', float('nan')):.1f} |")
        L.append("")
    tables = list(TFX_TABLES)
    known = {(t, b) for t, b, _, _ in tables}
    for d in sorted(R3.glob("px_*/*")):  # round-4 proxies: every arm vs the reference arms in the same pass
        if d.is_dir() and (d.parent.name, d.name) not in known:
            arms = list(json.loads((d / "info.json").read_text())["arms"]) if (d / "info.json").exists() else []
            refs = [r for r in ("g3ba4", "c0e57", "tb") if r in arms]
            tables.append((d.parent.name, d.name, [(a, r) for a in arms for r in refs if a != r], []))
    for tag, bench, pairs, share in tables:
        res = tfx_summary(tag, bench, None, pairs, share)
        if not res:
            continue
        S[f"tfx:{tag}:{bench}"] = res
        L.append(f"## tfx {tag} / {bench}: n {res['n_items']} items, {res['n_clusters']} clusters\n")
        L.append("| arm | KL | F | F ctx-copy | F other | top-1 | K R² unif / attn-w | V R² unif / attn-w |")
        L.append("|---|---|---|---|---|---|---|---|")
        for lab in res["arms"]:
            r = res[lab]
            kv = (f"{fmt(r['k_r2u'], 2)} / {fmt(r['k_r2w'], 2)} | {fmt(r['v_r2u'], 2)} / {fmt(r['v_r2w'], 2)}"
                  if "k_r2u" in r else "– | –")
            L.append(f"| {lab} | {fmt(r['kl'])} | {fmt(r['F'])} | {fmt(r['F_ctx_copy'])} | {fmt(r['F_other'])} | "
                     f"{fmt(r['top1'])} | {kv} |")
        L.append(f"| 8B split floor | {fmt(res['native_split']['kl'])} | | | | | | |")
        L.append(f"| 8B q-only | {fmt(res['Bq']['kl'])} | 1 | | | | | |")
        for k, v in res.items():
            if k.startswith(("d_kl:", "share:")):
                L.append(f"- {k}: {fmt(v)}")
        L.append("")
    R3.mkdir(parents=True, exist_ok=True)
    (R3 / "summary.json").write_text(json.dumps(S, indent=1, default=float))
    (R3 / "summary.md").write_text("\n".join(L))
    print("\n".join(L))


# (tag, bench, paired KL differences, gain shares (low arm, arm, high arm))
TFX_TABLES = [
    ("smoke", "zebralogic", [], []),
    ("a2", "zebralogic", [("matched", "tb"), ("matched", "gb")], [("gb", "matched", "tb")]),
    ("a1", "deveval", [("ob", "tb"), ("om", "tm")], [("tb", "ob", "tm")]),
    ("b1", "deveval", [("kbvm", "tb"), ("kmvb", "tb"), ("l0", "tb"), ("l1", "tb"), ("l2", "tb")],
     [("tb", "kbvm", "tm"), ("tb", "kmvb", "tm"), ("tb", "l0", "tm"), ("tb", "l1", "tm"), ("tb", "l2", "tm")]),
    ("c1", "deveval", [("s1", "tb"), ("m3b", "tb")], [("tb", "s1", "tm"), ("tb", "m3b", "tm")]),
    ("cap0", "deveval", [("k4", "k2"), ("k8", "k2"), ("k28", "k2"), ("ph28", "k2")], []),
    ("cap0", "zebralogic", [("k4", "k2"), ("k8", "k2"), ("k28", "k2"), ("ph28", "k2")], []),
]


def resolve(rc_name: str, root: Path) -> str:
    """Selected mapper file of ``rc_name`` under a store root (<root>/runconfigs, <root>/mappers)."""
    from kvt import store as kstore
    from kvt.evaluate_benchmark import _LAMBDA, _STANDARDIZE
    from kvt.runconfig import RunConfig

    rc = RunConfig.from_dict(json.loads((root / "runconfigs" / f"{rc_name}.json").read_text()))
    spec = rc.calibration_spec()
    old = kstore.MAPPER_ROOT
    kstore.MAPPER_ROOT = root / "mappers"
    try:
        rec = kstore.find("1.7B", "8B", lam=_LAMBDA, stride=spec.capture_stride, standardize=_STANDARDIZE,
                          calib_key=spec.key(), method=rc.method, k=None)
    finally:
        kstore.MAPPER_ROOT = old
    if rec is None:
        raise FileNotFoundError(f"{rc_name}: no selected mapper under {root}")
    return str(rec.path)


def valkl(args: argparse.Namespace) -> None:
    """Held-out GENERIC validation loss of map files (selection data, never eval data): documents of a stream jsonl after
    the first --skip-tokens tokens (the prefix the moments were fit on), first --prefix + --cont tokens of each
    (1.7B tokenizer, no special tokens). Per document: KL(8B native || 8B on the mapped prefix) over the continuation,
    KL of 8B on the continuation alone (no context), centred K/V R^2 of the prefix (token 0 excluded)."""
    import torch

    m = Models(args.device)
    arms = parse_arms(args.arms)
    arts = {n: synth(s, args.device) for n, s in arms.items()}
    od = R3 / "valkl" / args.tag
    od.mkdir(parents=True, exist_ok=True)
    (od / "info.json").write_text(json.dumps({"arms": arms, "stream": args.stream, "skip_tokens": args.skip_tokens,
                                              "prefix": args.prefix, "cont": args.cont, "n": args.n}, indent=1))
    seen, docs = 0, []
    with open(args.stream) as f:
        for line in f:
            r = json.loads(line)
            if seen < args.skip_tokens:
                seen += min(int(r.get("n_tokens", 4096)), 4096)
                continue
            docs.append(r)
            if len(docs) >= args.n:
                break
    for j, r in enumerate(docs):
        path = od / f"{j:03d}.npz"
        if path.exists():
            continue
        ids = m.tok.encode(r["text"].strip(), add_special_tokens=False)[:args.prefix + args.cont]
        if len(ids) < args.prefix + 64:
            continue
        split, cont = args.prefix, len(ids) - args.prefix
        dev = m.device
        with torch.inference_mode():
            t_logp = torch.log_softmax(m.B(input_ids=torch.tensor([ids], device=dev), use_cache=False,
                                           logits_to_keep=cont + 1).logits[0][:cont].float(), dim=-1)
            toks = torch.tensor(ids[split:], device=dev)
            out: dict[str, Any] = {}
            qlog = m.B(input_ids=torch.tensor([ids[split:]], device=dev), use_cache=False).logits[0]
            out["noctx.kl"] = token_metrics(t_logp[1:], qlog[:-1], toks[1:])["kl"]  # first cont token has no context
            nat = strip(m, native_prefix(m, ids[:split]), split)
            for name, art in arts.items():
                pref = bridged(m, art, ids[:split])
                slog, _, _ = run_tail(m.B, ids[split:], pref)
                out[f"{name}.kl"] = token_metrics(t_logp[1:], slog[:-1], toks[1:])["kl"]
                mapped = strip(m, pref, split)
                ku = torch.stack([r2_pair(mapped[l][0], nat[l][0], None)[0] for l in range(len(nat))])
                vu = torch.stack([r2_pair(mapped[l][1], nat[l][1], None)[0] for l in range(len(nat))])
                out[f"{name}.k_r2"], out[f"{name}.v_r2"] = ku, vu
                del pref, slog, mapped
            del nat
        np.savez_compressed(path, **{k: v.float().cpu().numpy() for k, v in out.items()})
        (od / f"{j:03d}.json").write_text(json.dumps({"doc_id": r.get("doc_id"), "stratum": r.get("stratum")}))
        print(f"[valkl] {args.tag} {j} {r.get('stratum')}: noctx {out['noctx.kl'].mean():.3f} " +
              " ".join(f"{n} {out[f'{n}.kl'].mean():.4f}" for n in arts), flush=True)
        torch.cuda.empty_cache()
    valsum(args.tag)


def valsum(tag: str) -> dict:
    """Mean validation KL per arm with SE over documents, the paired SE to the best arm, F_val, K/V R^2."""
    od = R3 / "valkl" / tag
    info = json.loads((od / "info.json").read_text())
    A = []
    for p in sorted(od.glob("[0-9][0-9][0-9].npz")):
        with np.load(p) as z:
            A.append({k: z[k] for k in z.files})
    arms = list(info["arms"])
    kl = {a: np.array([x[f"{a}.kl"].mean() for x in A]) for a in arms}
    nc = np.array([x["noctx.kl"].mean() for x in A])
    best = min(arms, key=lambda a: kl[a].mean())
    res = {"n_docs": len(A), "best": best, "arms": {}}
    lines = [f"valkl {tag}: n {len(A)} docs; best = {best}",
             "| arm | val KL (± SE) | Δ vs best (± paired SE) | F_val | K / V R² |", "|---|---|---|---|---|"]
    for a in arms:
        d = kl[a] - kl[best]
        se = float(d.std(ddof=1) / np.sqrt(len(d))) if len(d) > 1 else float("nan")
        row = {"kl": float(kl[a].mean()), "se": float(kl[a].std(ddof=1) / np.sqrt(len(A))), "d_best": float(d.mean()),
               "d_se": se, "F_val": float(kl[a].sum() / nc.sum()),
               "k_r2": float(np.mean([x[f"{a}.k_r2"].mean() for x in A])),
               "v_r2": float(np.mean([x[f"{a}.v_r2"].mean() for x in A]))}
        res["arms"][a] = row
        lines.append(f"| {a} | {row['kl']:.4f} ± {row['se']:.4f} | {row['d_best']:+.4f} ± {row['d_se']:.4f} | "
                     f"{row['F_val']:.3f} | {row['k_r2']:.3f} / {row['v_r2']:.3f} |")
    within = [a for a in arms if res["arms"][a]["d_best"] <= res["arms"][a]["d_se"] or a == best]
    res["within_1se"] = within
    lines.append(f"within 1 SE of best: {within}; no-context KL {nc.mean():.4f}")
    (od / "summary.json").write_text(json.dumps(res, indent=1))
    print("\n".join(lines))
    return res


def maptime(args: argparse.Namespace) -> None:
    """Inference cost per map file: parameters, FLOPs/token (2 x weights), and measured GPU time (bf16 eval path,
    kvt.arm.bridge_cache on a precomputed 1.7B cache) per 1k context tokens, vs 1.7B and 8B prefill of the same tokens.
    Median of --reps after one warm-up."""
    import statistics

    import torch

    from kvt.arm import bridge_cache

    m = Models(args.device)
    ids = (list(range(1000, 1000 + args.tokens)))
    x = torch.tensor([ids], device=m.device)

    def timed(fn: Any) -> float:
        fn()
        torch.cuda.synchronize()
        ts = []
        for _ in range(args.reps):
            t0 = time.time()
            fn()
            torch.cuda.synchronize()
            ts.append(time.time() - t0)
        return statistics.median(ts)

    with torch.inference_mode():
        tA = timed(lambda: m.A(input_ids=x, use_cache=True, logits_to_keep=1))
        tB = timed(lambda: m.B(input_ids=x, use_cache=True, logits_to_keep=1))
        src = m.A(input_ids=x, use_cache=True, logits_to_keep=1).past_key_values
        rows = []
        for spec in args.maps:
            name, _, path = spec.partition("=")
            art = _load(path, m.device)
            n_par = sum(int(torch.as_tensor(h.weights).numel()) for l in art.layer_maps
                        for h in (*l.key_maps, *l.value_maps))
            # head maps of one layer may share inputs; count the distinct (input x output) matmul size per layer
            t = timed(lambda: bridge_cache(m.A, m.B, art, src, bridge="mapped", source_rope=m.srope,
                                           target_rope=m.trope))
            from kvt.mapper import map_source_cache_to_target_cache_packed, pack_linear_mapper

            rt = pack_linear_mapper(art, device=m.device, dtype=torch.bfloat16)
            pos = torch.arange(args.tokens, device=m.device)
            legacy = [(l.keys, l.values) for l in __import__("kvt.mapper", fromlist=["x"]).normalise_cache_layers(src)]
            tp = timed(lambda: map_source_cache_to_target_cache_packed(legacy, rt, positions=pos, source_rope=m.srope,
                                                                         target_rope=m.trope))
            del rt
            # fused apply (kvt/map_fused.py) through the same eval path: bridge_cache with KVT_MAP_FUSED=1; the first
            # (warm-up) call packs the weights, timed separately
            from kvt.map_fused import FusedLinearMapper, clear_fused_cache, get_fused

            torch.cuda.synchronize()
            t0 = time.time()
            packed = get_fused(art, device=torch.device(m.device), dtype=torch.bfloat16)
            torch.cuda.synchronize()
            t_pack = time.time() - t0
            old_env = os.environ.get("KVT_MAP_FUSED")
            os.environ["KVT_MAP_FUSED"] = "1"
            try:
                torch.cuda.reset_peak_memory_stats()
                base_mem = torch.cuda.memory_allocated()
                tf = timed(lambda: bridge_cache(m.A, m.B, art, src, bridge="mapped", source_rope=m.srope,
                                                target_rope=m.trope))
                peak_gb = (torch.cuda.max_memory_allocated() - base_mem) / 1e9
            finally:
                if old_env is None:
                    os.environ.pop("KVT_MAP_FUSED", None)
                else:
                    os.environ["KVT_MAP_FUSED"] = old_env
            rows.append({"map": name, "params_B": n_par / 1e9, "gflop_per_tok": 2 * n_par / 1e9,
                         "ms_per_1k": 1000 * t / args.tokens * 1000, "ms_per_1k_packed": 1000 * tp / args.tokens * 1000,
                         "ms_per_1k_fused": 1000 * tf / args.tokens * 1000,
                         "fused_mode": packed.mode if isinstance(packed, FusedLinearMapper) else f"not fused: {packed}",
                         "fused_pack_s": round(t_pack, 3), "fused_peak_extra_GB": round(peak_gb, 2),
                         "fused_weights_GB": round(packed.resident_bytes / 1e9, 2)
                         if isinstance(packed, FusedLinearMapper) else None})
            print(json.dumps(rows[-1]), flush=True)
            del art, packed
            clear_fused_cache()
            torch.cuda.empty_cache()
    out = {"tokens": args.tokens, "ms_per_1k_prefill_1.7B": 1000 * tA / args.tokens * 1000,
           "ms_per_1k_prefill_8B": 1000 * tB / args.tokens * 1000, "maps": rows}
    for r in rows:
        r["share_of_8B_prefill_time"] = r["ms_per_1k"] / out["ms_per_1k_prefill_8B"]
        r["share_of_8B_prefill_time_packed"] = r["ms_per_1k_packed"] / out["ms_per_1k_prefill_8B"]
        r["share_of_8B_prefill_time_fused"] = r["ms_per_1k_fused"] / out["ms_per_1k_prefill_8B"]
        r["share_of_8B_prefill_flops"] = r["gflop_per_tok"] / 16.0
    print(json.dumps(out, indent=1))
    R3.mkdir(parents=True, exist_ok=True)
    (R3 / f"maptime_{args.tokens}{args.suffix}.json").write_text(json.dumps(out, indent=1))


def fusedcheck(args: argparse.Namespace) -> None:
    """Fused map apply (kvt/map_fused.py, KVT_MAP_FUSED=1) vs the per-head eval path, both through
    kvt.arm.bridge_cache (bf16) on the first --n tf items of each --benches: per map and context, the max over layers of
    the K / V max-abs error and relative Frobenius error ||fused - old|| / ||old|| (keys with B's RoPE, as cached), and
    8B teacher-forced on its own response (first --tokens rows): token KL(old || fused), top-1 agreement, and each
    path's KL vs the native 8B teacher (KL(native || old), KL(native || fused))."""
    import os

    import torch

    from kvt.arm import bridge_cache
    from kvt.map_fused import FusedLinearMapper, clear_fused_cache, get_fused

    m = Models(args.device)
    dev = m.device
    items = []
    for bench in args.benches:
        tis, _ = tf_items(m, bench, args.n)
        items += [(bench, ti) for ti, _l, _it in tis[:args.n]]
    old_env = os.environ.get("KVT_MAP_FUSED")

    def bridged_with(art: Any, c: Any, flag: str) -> list:
        os.environ["KVT_MAP_FUSED"] = flag
        try:
            return list(bridge_cache(m.A, m.B, art, c, bridge="mapped", source_rope=m.srope, target_rope=m.trope))
        finally:
            if old_env is None:
                os.environ.pop("KVT_MAP_FUSED", None)
            else:
                os.environ["KVT_MAP_FUSED"] = old_env

    teach = {}
    for bench, ti in items:  # native 8B teacher rows (as tfx: full forward, use_cache=False)
        ids = list(ti.ids)
        cont = len(ids) - ti.split
        t_n = min(ti.t_len, args.tokens)
        with torch.inference_mode():
            lg = m.B(input_ids=torch.tensor([ids], device=dev), use_cache=False, logits_to_keep=cont).logits[0]
            teach[ti.id] = torch.log_softmax(lg[ti.q_len - 1:ti.q_len - 1 + t_n].float(), dim=-1)
        del lg
    out: dict[str, Any] = {"items": [(b, ti.id, ti.split, min(ti.t_len, args.tokens)) for b, ti in items], "maps": {}}
    for spec in args.maps:
        name, _, path = spec.partition("=")
        art = _load(path, dev)
        packed = get_fused(art, device=torch.device(dev), dtype=torch.bfloat16)
        rec: dict[str, Any] = {"path": path, "mode": packed.mode if isinstance(packed, FusedLinearMapper)
                               else f"not fused: {packed}", "per_item": []}
        for bench, ti in items:
            ids = list(ti.ids)
            split, q_len = ti.split, ti.q_len
            t_n = min(ti.t_len, args.tokens)
            rows = slice(q_len - 1, q_len - 1 + t_n)
            toks = torch.tensor(ids[split + q_len:split + q_len + t_n], device=dev)
            with torch.inference_mode():
                c = m.A(input_ids=torch.tensor([ids[:split]], device=dev), use_cache=True,
                        logits_to_keep=1).past_key_values
                po = bridged_with(art, c, "0")
                pf = bridged_with(art, c, "1")
                del c
                err = {}
                for kind, i in (("k", 0), ("v", 1)):
                    mx = rel = rmax = 0.0
                    for lo, lf in zip(po, pf):
                        a, b = lo[i].float(), lf[i].float()
                        d = (b - a)
                        mx = max(mx, float(d.abs().max()))
                        rmax = max(rmax, float(d.abs().max() / a.abs().max().clamp_min(1e-30)))
                        rel = max(rel, float(d.norm() / a.norm().clamp_min(1e-30)))
                    err[f"{kind}_max_abs"], err[f"{kind}_max_abs_over_max"], err[f"{kind}_rel_fro"] = mx, rmax, rel
                lo_, _, _ = run_tail(m.B, ids[split:], po)
                lf_, _, _ = run_tail(m.B, ids[split:], pf)
                del po, pf
                o_lp = torch.log_softmax(lo_[rows].float(), dim=-1)
                tm = token_metrics(o_lp, lf_[rows], toks)
                kn_o = token_metrics(teach[ti.id], lo_[rows], toks)["kl"]
                kn_f = token_metrics(teach[ti.id], lf_[rows], toks)["kl"]
                del lo_, lf_, o_lp
            r = {"bench": bench, "id": ti.id, "T": split, "t": t_n, **err,
                 "kl_old_fused_mean": float(tm["kl"].mean()), "kl_old_fused_max": float(tm["kl"].max()),
                 "top1_agree": float(tm["top1"].float().mean()),
                 "kl_native_old": float(kn_o.mean()), "kl_native_fused": float(kn_f.mean())}
            rec["per_item"].append(r)
            print(f"[fusedcheck] {name} {bench} {ti.id} T={split} t={t_n}: " + " ".join(
                f"{k} {v:.3g}" for k, v in r.items() if isinstance(v, float)), flush=True)
            torch.cuda.empty_cache()
        pi = rec["per_item"]
        rec["summary"] = {k: max(x[k] for x in pi) for k in ("k_max_abs", "v_max_abs", "k_rel_fro", "v_rel_fro",
                                                              "k_max_abs_over_max", "v_max_abs_over_max",
                                                              "kl_old_fused_mean", "kl_old_fused_max")}
        rec["summary"]["kl_old_fused_tokmean"] = sum(x["kl_old_fused_mean"] * x["t"] for x in pi) / sum(
            x["t"] for x in pi)
        rec["summary"]["top1_agree_min"] = min(x["top1_agree"] for x in pi)
        rec["summary"]["kl_native_old_mean"] = sum(x["kl_native_old"] for x in pi) / len(pi)
        rec["summary"]["kl_native_fused_mean"] = sum(x["kl_native_fused"] for x in pi) / len(pi)
        out["maps"][name] = rec
        print(f"[fusedcheck] {name} SUMMARY {json.dumps(rec['summary'])}", flush=True)
        del art, packed
        clear_fused_cache()
        torch.cuda.empty_cache()
    R3.mkdir(parents=True, exist_ok=True)
    (R3 / "fusedcheck.json").write_text(json.dumps(out, indent=1))


# ============================================================================================ longval
LV_BINS = ((0, 1024, "0-1k"), (1024, 2048, "1-2k"), (2048, 4096, "2-4k"), (4096, 1 << 30, "4k+"))
LV_DATA = "reasoning:generic-selfstudy"


def longval_rows(m: Models, args: argparse.Namespace) -> list[dict]:
    """Held-out rows (prompt ids, tail, turn, thinking) exactly as the fit builds them; turns from the fit's store."""
    from kvt.distill import mixed_thinking_requests, policy_continuations, policy_store_path
    from kvt.reasoning_corpus import distill_docs, parse_data, row_thinking, selfstudy_rows

    data = getattr(args, "data", None) or LV_DATA  # gendrift --data: another prompts-only row source (e.g. fresh K&K)
    n_tr, n_he = args.n_train, args.n_heldout
    tr, he, tc, hc = distill_docs(data, m.tok, n_train=n_tr, n_heldout=n_he, cont_len=args.cap,
                                  max_len=args.max_len, mode="natural")
    docs, conts = [*tr, *he], [*tc, *hc]
    prompts = [d[:-c] for d, c in zip(docs, conts)]
    ft, fh = row_thinking(data, n_train=n_tr, n_heldout=n_he)
    thinking = [*ft, *fh]
    tails, reqs = mixed_thinking_requests(m.tok, prompts, thinking, args.cap)
    over = dict(x.split("=", 1) for x in (args.rollouts or []))  # on=<file> off=<file>
    turns: dict[int, list[int]] = {}
    src: dict[str, str] = {}
    pick = [int(x) for x in args.rows.split(",")] if args.rows else list(range(n_he))
    need = {n_tr + j for j in pick}
    for r in reqs:
        kind = "on" if r["flag"] else "off"
        if not need & set(r["idx"]):  # no picked row in this thinking group: its rollouts are not needed
            continue
        path = Path(over.get(kind) or policy_store_path(m_decode(), r["prefixes"], r["cap"], seed=0,
                                                        sampling=r["sampling"], stop_ids=r["stop_ids"],
                                                        item_keys=r["item_keys"]))
        if path.exists():
            rec = json.loads(path.read_text())
            if len(rec["continuations"]) != len(r["idx"]) or rec.get("cont_len") != r["cap"]:
                raise ValueError(f"{path}: {len(rec['continuations'])} turns / cap {rec.get('cont_len')}, expected "
                                 f"{len(r['idx'])} / {r['cap']}")
            turns.update(zip(r["idx"], rec["continuations"]))
            src[kind] = str(path)
            continue
        if not args.generate:
            raise FileNotFoundError(f"thinking-{kind} rollouts not stored ({path}); the fit has not sampled them yet -- "
                                    "rerun later or pass --generate (held-out rows only, same function / seeds / cap)")
        sel = [j for j, i in enumerate(r["idx"]) if i >= n_tr]
        got = policy_continuations(m.B, m_decode(), [r["prefixes"][j] for j in sel], r["cap"], seed=0,
                                   sampling=r["sampling"], stop_ids=r["stop_ids"],
                                   item_keys=[r["item_keys"][j] for j in sel])
        turns.update(zip([r["idx"][j] for j in sel], got))
        src[kind] = f"generated (held-out only, item keys = fit indices) into {os.environ.get('KVT_POLICY_STORE')}"
    meta = selfstudy_rows(parse_data(data)[0], n_tr + n_he, None)
    order = meta[n_he:] + meta[:n_he]  # distill_docs order: [*train, *held-out]
    out = []
    for j in pick:
        i = n_tr + j
        out.append({"row": j, "index": i, "id": order[i]["id"], "family": order[i]["family"], "thinking": thinking[i],
                    "prompt": prompts[i], "tail": tails[i], "turn": turns[i], "sources": src,
                    "source": order[i].get("source"), "gold": order[i].get("gold")})
    return out


def m_decode() -> str:
    from why_long_output import DECODE

    return DECODE


def _hidden(model: Any, ids: list[int], prefix: list | None, start: int) -> Any:
    """Final-layer hidden states (after the final norm) of positions [start, len(ids)): native over the whole ids, or,
    with ``prefix`` (a legacy (K, V) list of ids[:start], e.g. the mapped cache), on top of it -- the fit's student
    forward (kvt.distill.DocObjective.loss) through the backbone, logits computed in chunks by the caller."""
    import torch

    from kvt.cache_adapter import create_dynamic_cache
    from kvt.decode import model_device

    dev = model_device(model)
    with torch.inference_mode():
        if prefix is None:
            h = model.model(input_ids=torch.tensor([ids], device=dev), use_cache=False).last_hidden_state[0, start:]
        else:
            cache = create_dynamic_cache(tuple((k.to(dev), v.to(dev)) for k, v in prefix))
            prefix.clear()
            pos = torch.arange(start, len(ids), device=dev)
            h = model.model(input_ids=torch.tensor([ids[start:]], device=dev), past_key_values=cache,
                            cache_position=pos, position_ids=pos[None], use_cache=True).last_hidden_state[0]
            del cache
    return h


def _kl_nll(model: Any, th: Any, sh: Any | None, nxt: Any, chunk: int = 1024) -> tuple[Any, Any, Any]:
    """Per position: KL(teacher || student) (full vocab) and NLL of the realised next token under student and
    teacher (``nxt`` = next token ids, -1 = none). ``sh`` None -> teacher NLL only."""
    import torch

    kl, ns, nt = [], [], []
    with torch.inference_mode():
        for a in range(0, th.shape[0], chunk):
            tl = torch.log_softmax(model.lm_head(th[a:a + chunk]).float(), -1)
            y = nxt[a:a + chunk]
            ok = y >= 0
            g = lambda lp: torch.where(ok, -lp.gather(-1, y.clamp(min=0)[:, None])[:, 0], torch.full_like(lp[:, 0], float("nan")))
            nt.append(g(tl))
            if sh is not None:
                sl = torch.log_softmax(model.lm_head(sh[a:a + chunk]).float(), -1)
                kl.append((tl.exp() * (tl - sl)).sum(-1))
                ns.append(g(sl))
                del sl
            del tl
    cat = lambda xs: torch.cat(xs).cpu().numpy() if xs else None
    return cat(kl), cat(ns), cat(nt)


def longval(args: argparse.Namespace) -> None:
    import torch

    m = Models(args.device)
    arms = parse_arms(args.arms)
    od = R3 / "longval" / args.tag
    od.mkdir(parents=True, exist_ok=True)
    rows = longval_rows(m, args)
    info_p = od / "info.json"
    info = json.loads(info_p.read_text()) if info_p.exists() else {}
    info.update({"data": LV_DATA, "cap": args.cap, "max_len": args.max_len, "n_train": args.n_train,
                 "n_heldout": args.n_heldout, "rollouts": rows[0]["sources"] if rows else {},
                 "arms": {**info.get("arms", {}), **arms}})
    info_p.write_text(json.dumps(info, indent=1))
    for r in rows:
        ids = r["prompt"] + r["tail"] + r["turn"]
        split = len(r["prompt"])
        base = od / f"{r['row']:03d}"
        todo = {n: s for n, s in arms.items() if not Path(f"{base}.{n}.npz").exists()}
        if not todo:
            continue
        dev = m.device
        nxt = torch.tensor(ids[split + 1:] + [-1], device=dev)
        th = _hidden(m.B, ids, None, split)
        if not Path(f"{base}.native.npz").exists():
            _, _, nt = _kl_nll(m.B, th, None, nxt)
            np.savez_compressed(f"{base}.native.npz", nll=nt)
            Path(f"{base}.json").write_text(json.dumps({k: r[k] for k in ("row", "id", "family", "thinking")} | {
                "prompt_tokens": split, "tail_tokens": len(r["tail"]), "turn_tokens": len(r["turn"]),
                "positions": len(ids) - split, "stopped": bool(r["turn"]) and r["turn"][-1] in m.stop}))
        for name, spec in todo.items():
            art = synth(spec, dev)
            pref = bridged(m, art, ids[:split])
            sh = _hidden(m.B, ids, pref, split)
            kl, ns, _ = _kl_nll(m.B, th, sh, nxt)
            np.savez_compressed(f"{base}.{name}.npz", kl=kl, nll=ns)
            print(f"[longval] {args.tag} row {r['row']} {r['family']} think={r['thinking']} T={len(ids) - split} "
                  f"{name}: KL {np.nanmean(kl):.4f} NLL {np.nanmean(ns):.3f}", flush=True)
            del art, pref, sh
            torch.cuda.empty_cache()
        del th
    longsum(args.tag)


def longsum(tag: str) -> dict:
    """Per arm (rows weighted equally): mean KL +- SE, paired delta vs the best, position bins, thinking split, NLL."""
    od = R3 / "longval" / tag
    info = json.loads((od / "info.json").read_text())
    metas = {int(p.stem): json.loads(p.read_text()) for p in od.glob("[0-9][0-9][0-9].json")}
    arms = [a for a in info["arms"] if any(Path(f"{od}/{j:03d}.{a}.npz").exists() for j in metas)]
    data: dict[str, dict[int, dict]] = {a: {} for a in arms}
    for a in arms:
        for j in metas:
            p = od / f"{j:03d}.{a}.npz"
            if p.exists():
                with np.load(p) as z:
                    data[a][j] = {"kl": z["kl"], "nll": z["nll"]}
    native = {}
    for j in metas:
        with np.load(od / f"{j:03d}.native.npz") as z:
            native[j] = z["nll"]
    common = sorted(set.intersection(*(set(v) for v in data.values()))) if data else []
    se = lambda x: float(np.std(x, ddof=1) / np.sqrt(len(x))) if len(x) > 1 else float("nan")
    row_kl = {a: np.array([data[a][j]["kl"].mean() for j in common]) for a in arms}
    best = min(arms, key=lambda a: row_kl[a].mean()) if arms else None
    res: dict[str, Any] = {"tag": tag, "n_rows": len(common), "cap": info.get("cap"), "best": best, "arms": {},
                           "native_nll": float(np.mean([np.nanmean(native[j]) for j in common])) if common else None,
                           "response_positions_p50_max": [int(np.median([metas[j]["positions"] for j in common])),
                                                          int(max(metas[j]["positions"] for j in common))] if common else None}
    lines = [f"longval {tag}: {len(common)} rows (cap {info.get('cap')}), best = {best}; native 8B NLL "
             f"{res['native_nll']:.4f}" if common else f"longval {tag}: no rows",
             "| arm | KL ± SE | Δ vs best ± paired SE | " + " | ".join(f"KL {b[2]} (n)" for b in LV_BINS)
             + " | KL think on / off | NLL mapped |", "|---" * (5 + len(LV_BINS)) + "|"]
    for a in arms:
        d = row_kl[a] - row_kl[best]
        bins = {}
        for lo, hi, lab in LV_BINS:
            v = np.array([data[a][j]["kl"][lo:hi].mean() for j in common if len(data[a][j]["kl"]) > lo])
            bins[lab] = {"kl": float(v.mean()) if len(v) else None, "se": se(v), "n": int(len(v))}
        on = np.array([data[a][j]["kl"].mean() for j in common if metas[j]["thinking"]])
        off = np.array([data[a][j]["kl"].mean() for j in common if not metas[j]["thinking"]])
        fam = {}
        for f in sorted({metas[j]["family"] for j in common}):
            v = np.array([data[a][j]["kl"].mean() for j in common if metas[j]["family"] == f])
            fam[f] = {"kl": float(v.mean()), "se": se(v), "n": int(len(v))}
        nll = np.array([np.nanmean(data[a][j]["nll"]) for j in common])
        row = {"kl": float(row_kl[a].mean()), "se": se(row_kl[a]), "d_best": float(d.mean()), "d_se": se(d),
               "bins": bins, "kl_think_on": float(on.mean()) if len(on) else None,
               "kl_think_off": float(off.mean()) if len(off) else None, "by_family": fam,
               "nll": float(nll.mean()), "nll_se": se(nll),
               "kl_token_weighted": float(np.concatenate([data[a][j]["kl"] for j in common]).mean())}
        res["arms"][a] = row
        bt = " | ".join("—" if bins[b[2]]["kl"] is None else f"{bins[b[2]]['kl']:.4f} ({bins[b[2]]['n']})" for b in LV_BINS)
        lines.append(f"| {a} | {row['kl']:.4f} ± {row['se']:.4f} | {row['d_best']:+.4f} ± {row['d_se']:.4f} | {bt} | "
                     f"{row['kl_think_on'] if row['kl_think_on'] is None else round(row['kl_think_on'], 4)} / "
                     f"{row['kl_think_off'] if row['kl_think_off'] is None else round(row['kl_think_off'], 4)} | "
                     f"{row['nll']:.4f} ± {row['nll_se']:.4f} |")
    within = [a for a in arms if a == best or res["arms"][a]["d_best"] <= res["arms"][a]["d_se"]]
    res["within_1se"] = within
    lines.append(f"within 1 SE of best: {within}")
    (od / "summary.json").write_text(json.dumps(res, indent=1))
    (od / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return res


# ============================================================================================ gendrift
GD_BINS = ((0, 256), (256, 1024), (1024, 2048), (2048, 4096), (4096, 8192))


def gendrift_rows(n_heldout: int = 100, n_code: int = 10, n_chat: int = 10) -> str:
    """Held-out positions (comma list) of the default gendrift set: every puzzle row (thinking on; K&K / FLD /
    OpenThoughts), plus the n_code code rows and n_chat AM-chat rows with the LONGEST prompts (ties: row order)."""
    from kvt.reasoning_corpus import selfstudy_rows

    he = selfstudy_rows("generic-selfstudy", 1380, None)[:n_heldout]
    pz = [j for j, r in enumerate(he) if r["family"] == "puzzle"]
    longest = lambda f, k: sorted((j for j, r in enumerate(he) if r["family"] == f),
                                  key=lambda j: (-he[j]["prefix_tokens"], j))[:k]
    return ",".join(map(str, sorted(pz + longest("code", n_code) + longest("chat", n_chat))))


def gendrift(args: argparse.Namespace) -> None:
    """Own-trajectory drift (generic, never eval data): per map arm, 8B samples its OWN turn on the map's cache of the
    prompt (kvt.distill.policy_continuations with mapped=, the fit's student-rollout path: A prefills the prompt, the
    eval-path bridge maps it, 8B decodes tail + turn; same tail / thinking flag / per-row seed as the fit, eval
    sampling: kvt.reason SAMPLING for thinking-on rows, SAMPLING_NOTHINK otherwise; cap = --cap tokens of tail + turn).
    Forward only: own KL = KL(8B native || 8B on the mapped cache) along the arm's own tokens; TF KL = the same along
    8B's natural turn (the fit's rollouts at --tf-cap, truncated to --cap) -> OUT/round3/gendrift/<tag>/<row>.<arm>.npz."""
    import torch

    from kvt.distill import chat_stop_ids, policy_continuations
    from kvt.reason import SAMPLING, SAMPLING_NOTHINK

    m = Models(args.device)
    arms = parse_arms(args.arms)
    od = R3 / "gendrift" / args.tag
    od.mkdir(parents=True, exist_ok=True)
    data = args.data or LV_DATA
    rows_arg = args.rows or (gendrift_rows() if data == LV_DATA else ",".join(map(str, range(args.n_heldout))))
    ns = argparse.Namespace(cap=args.tf_cap, max_len=args.tf_max_len, n_train=args.n_train, n_heldout=args.n_heldout,
                            rows=rows_arg, rollouts=args.rollouts, generate=args.generate, data=data)
    rows = longval_rows(m, ns)
    info_p = od / "info.json"
    info = json.loads(info_p.read_text()) if info_p.exists() else {}
    info.update({"data": data, "cap": args.cap, "tf_cap": args.tf_cap, "tf_max_len": args.tf_max_len, "rows": rows_arg,
                 "tf_rollouts": rows[0]["sources"] if rows else {}, "arms": {**info.get("arms", {}), **arms}})
    info_p.write_text(json.dumps(info, indent=1))
    stop = chat_stop_ids(m.tok)
    dev = m.device
    for name, spec in arms.items():
        todo = [r for r in rows if not (od / f"{r['row']:03d}.{name}.npz").exists()]
        if not todo:
            continue
        art = synth(spec, dev)
        own: dict[int, list[int]] = {}
        for flag, sampling in ((True, SAMPLING), (False, SAMPLING_NOTHINK)):
            grp = [r for r in todo if bool(r["thinking"]) == flag]
            if not grp:
                continue
            budget = args.cap - len(grp[0]["tail"])
            got = policy_continuations(m.B, m_decode(), [r["prompt"] + r["tail"] for r in grp], budget, seed=0,
                                       sampling=sampling, stop_ids=stop,
                                       mapped=(m.A, art, [len(r["prompt"]) for r in grp]),
                                       item_keys=[str(r["index"]) for r in grp])
            own.update({r["row"]: c for r, c in zip(grp, got)})
        for r in todo:
            split = len(r["prompt"])
            out: dict[str, Any] = {}
            for kind, turn in (("own", own[r["row"]]), ("tf", r["turn"][: args.cap - len(r["tail"])])):
                ids = r["prompt"] + r["tail"] + turn
                nxt = torch.tensor(ids[split + 1:] + [-1], device=dev)
                th = _hidden(m.B, ids, None, split)
                sh = _hidden(m.B, ids, bridged(m, art, ids[:split]), split)
                kl, _, nt = _kl_nll(m.B, th, sh, nxt)
                out[f"{kind}_kl"], out[f"{kind}_natp"] = kl, np.exp(-nt)
                del th, sh
            budget = args.cap - len(r["tail"])
            ot = own[r["row"]]
            meta = {"row": r["row"], "id": r["id"], "family": r["family"], "thinking": r["thinking"],
                    "own_turn": len(ot), "own_stopped": bool(ot) and ot[-1] in stop,
                    "own_capped": len(ot) >= budget and not (ot and ot[-1] in stop), "tf_turn_full": len(r["turn"]),
                    "source": r.get("source")}
            if r.get("source") == "kk" and isinstance(r.get("gold"), list):  # K&K: own answer vs gold roles
                from kvt.generic_data import kk_answer_correct

                meta["own_correct"] = kk_answer_correct(m.tok.decode(ot, skip_special_tokens=False), r["gold"])
                meta["tf_correct"] = kk_answer_correct(m.tok.decode(r["turn"], skip_special_tokens=False), r["gold"])
            np.savez_compressed(od / f"{r['row']:03d}.{name}.npz", **out)
            (od / f"{r['row']:03d}.{name}.json").write_text(json.dumps(meta))
            print(f"[gendrift] {args.tag} {name} row {r['row']} {r['family']} think={r['thinking']} own {len(ot)} tok "
                  f"(capped {meta['own_capped']}): own KL {out['own_kl'].mean():.4f} TF KL {out['tf_kl'].mean():.4f}",
                  flush=True)
            torch.cuda.empty_cache()
        del art
    gendsum(args.tag)


def _boot_se(fn: Any, n: int, reps: int = 2000) -> float:
    rng = np.random.default_rng(0)
    vals = [fn(rng.integers(0, n, n)) for _ in range(reps)]
    vals = [v for v in vals if np.isfinite(v)]
    return float(np.std(vals, ddof=1)) if len(vals) > 1 else float("nan")


def gendsum(tag: str) -> dict:
    """Per arm and bin (balanced: rows whose own AND TF positions reach the bin): own KL, TF KL (token means of the
    pooled rows), ratio own/TF of the token means (ratio of sums), bootstrap SE over rows; pooled late 1k-8k ratio;
    fraction of own trajectories hitting the cap; native p < .01 events per 1k own tokens."""
    od = R3 / "gendrift" / tag
    info = json.loads((od / "info.json").read_text())
    res: dict[str, Any] = {"tag": tag, "cap": info["cap"], "arms": {}}
    lines = [f"gendrift {tag} (cap {info['cap']}; TF = fit rollouts at cap {info['tf_cap']}, truncated)",
             "| arm | n | " + " | ".join(f"{lo}-{hi}: own / TF / ratio ± SE (n)" for lo, hi in GD_BINS)
             + " | late 1k-8k ratio ± SE (n) | capped | natp<.01 per 1k |", "|---" * (5 + len(GD_BINS)) + "|"]
    for a in info["arms"]:
        A, M = [], []
        for p in sorted(od.glob(f"[0-9][0-9][0-9].{a}.npz")):
            with np.load(p) as z:
                A.append({k: z[k] for k in z.files})
            M.append(json.loads(p.with_suffix(".json").read_text()))
        if not A:
            continue
        r: dict[str, Any] = {"n": len(A), "bins": {}}

        def bin_stats(lo: int, hi: int) -> dict | None:
            on_n = np.array([x["own_kl"][lo:hi].sum() for x in A])
            on_d = np.array([len(x["own_kl"][lo:hi]) for x in A], float)
            tf_n = np.array([x["tf_kl"][lo:hi].sum() for x in A])
            tf_d = np.array([len(x["tf_kl"][lo:hi]) for x in A], float)
            idx = np.flatnonzero((on_d > 0) & (tf_d > 0))
            if len(idx) == 0:
                return None
            rat = lambda s: float((on_n[s].sum() / on_d[s].sum()) / (tf_n[s].sum() / tf_d[s].sum()))
            return {"n": int(len(idx)), "own": float(on_n[idx].sum() / on_d[idx].sum()),
                    "tf": float(tf_n[idx].sum() / tf_d[idx].sum()), "ratio": rat(idx),
                    "ratio_se": _boot_se(lambda b: rat(idx[b]), len(idx)) if len(idx) > 1 else float("nan")}

        for lo, hi in GD_BINS:
            r["bins"][f"{lo}-{hi}"] = bin_stats(lo, hi)
        r["late_1k_8k"] = bin_stats(1024, 8192)
        r["capped_frac"] = float(np.mean([x["own_capped"] for x in M]))
        own_tok = sum(len(x["own_natp"]) for x in A)
        r["natp_events_per_1k"] = float(1000 * sum(int((x["own_natp"] < 0.01).sum()) for x in A) / max(1, own_tok))
        r["own_len_mean"] = float(np.mean([x["own_turn"] for x in M]))
        res["arms"][a] = r
        f = lambda b: "—" if b is None else f"{b['own']:.4f} / {b['tf']:.4f} / {b['ratio']:.2f} ± {b['ratio_se']:.2f} ({b['n']})"
        lines.append(f"| {a} | {len(A)} | " + " | ".join(f(r["bins"][f"{lo}-{hi}"]) for lo, hi in GD_BINS)
                     + f" | {f(r['late_1k_8k'])} | {r['capped_frac']:.2f} | {r['natp_events_per_1k']:.2f} |")
    (od / "summary.json").write_text(json.dumps(res, indent=1))
    (od / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return res


def gdpair(args: argparse.Namespace) -> dict:
    """Paired child - parent gendrift readout (LOGO-KK, report 1015 §10.13) per row source (e.g. kk / fld): rows where
    BOTH arms' own trajectories and the TF trace reach the late window [--lo, --hi); per arm: late own/TF ratio (ratio
    of token sums), absolute own KL (token mean), native p<.01 hazard per 1k own tokens in the window; delta = child -
    parent, bootstrap over prompts (same resamples for both arms); plus own-answer accuracy where scored."""
    od = R3 / "gendrift" / args.tag
    lo, hi = args.lo, args.hi
    load = lambda a, p: (dict(np.load(p)), json.loads(p.with_suffix(".json").read_text()))
    rows = {}
    for p in sorted(od.glob(f"[0-9][0-9][0-9].{args.parent}.npz")):
        q = p.with_name(p.name.replace(f".{args.parent}.npz", f".{args.child}.npz"))
        if q.exists():
            rows[p.name[:3]] = (load(args.parent, p), load(args.child, q))
    out: dict[str, Any] = {"tag": args.tag, "parent": args.parent, "child": args.child, "window": [lo, hi], "sources": {}}
    lines = [f"gdpair {args.tag}: {args.child} - {args.parent}, window {lo}-{hi} (rows where both own and TF reach {lo})",
             "| source | n | ratio parent / child / Δ [95% CI] | own KL parent / child / Δ [95% CI] | hazard/1k parent / "
             "child / Δ [95% CI] | acc parent / child (n) |", "|---|---|---|---|---|---|"]
    srcs = sorted({x[0][1].get("source") or "all" for x in rows.values()})
    for src in srcs:
        sel = [k for k, x in rows.items() if (x[0][1].get("source") or "all") == src]
        acc = {}
        for side, j in (("parent", 0), ("child", 1)):
            v = [rows[k][j][1].get("own_correct") for k in sel]
            v = [x for x in v if x is not None]
            acc[side] = (float(np.mean(v)), len(v)) if v else None
        use = [k for k in sel if all(len(rows[k][j][0]["own_kl"]) > lo and len(rows[k][j][0]["tf_kl"]) > lo
                                     for j in (0, 1))]
        if not use:
            continue

        def sums(j: int) -> np.ndarray:  # per row: own sum, own n, tf sum, tf n, hazard events
            a = []
            for k in use:
                z = rows[k][j][0]
                o, t, pn = z["own_kl"][lo:hi], z["tf_kl"][lo:hi], z["own_natp"][lo:hi]
                a.append([o.sum(), len(o), t.sum(), len(t), (pn < 0.01).sum()])
            return np.array(a, float)

        P, C = sums(0), sums(1)
        stat = lambda X, b: (X[b, 0].sum() / X[b, 1].sum() / (X[b, 2].sum() / X[b, 3].sum()),
                             X[b, 0].sum() / X[b, 1].sum(), 1000 * X[b, 4].sum() / X[b, 1].sum())
        allb = np.arange(len(use))
        sp, sc = stat(P, allb), stat(C, allb)
        rng = np.random.default_rng(0)
        boots = []
        for _ in range(4000):
            b = rng.integers(0, len(use), len(use))
            boots.append(np.subtract(stat(C, b), stat(P, b)))
        boots = np.array(boots)
        ci = np.percentile(boots, [2.5, 97.5], axis=0)
        res = {"n": len(use), "n_rows": len(sel), "acc": acc}
        for i, nm in enumerate(("ratio", "own_kl", "hazard_per_1k")):
            res[nm] = {"parent": float(sp[i]), "child": float(sc[i]), "delta": float(sc[i] - sp[i]),
                       "ci": [float(ci[0, i]), float(ci[1, i])]}
        out["sources"][src] = res
        f = lambda d, w: f"{d['parent']:.{w}f} / {d['child']:.{w}f} / {d['delta']:+.{w}f} [{d['ci'][0]:+.{w}f}, {d['ci'][1]:+.{w}f}]"
        fa = lambda a: "—" if a is None else f"{a[0]:.3f} ({a[1]})"
        lines.append(f"| {src} | {len(use)}/{len(sel)} | {f(res['ratio'], 2)} | {f(res['own_kl'], 4)} | "
                     f"{f(res['hazard_per_1k'], 2)} | {fa(acc['parent'])} / {fa(acc['child'])} |")
    (od / f"gdpair.{args.child}-{args.parent}.json").write_text(json.dumps(out, indent=1))
    (od / f"gdpair.{args.child}-{args.parent}.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return out


# ============================================================================================ CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="mode", required=True)
    p = sub.add_parser("tfx")
    p.add_argument("--bench", required=True)
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--tag", required=True)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--kvw", action="store_true")
    p.add_argument("--smoke", type=int, default=0)
    p.add_argument("--device", default="cuda:0")
    p = sub.add_parser("r2curve")
    p.add_argument("--bench", default="zebralogic")
    p.add_argument("--n", type=int, default=50)
    p.add_argument("--a", required=True, help="map at a = 1 (task base)")
    p.add_argument("--b", required=True, help="map at a = 0 (generic base)")
    p.add_argument("--target-k", type=float, default=0.67)
    p.add_argument("--target-v", type=float, default=0.51)
    p.add_argument("--device", default="cuda:0")
    sub.add_parser("summ")
    p = sub.add_parser("valkl")
    p.add_argument("--stream", required=True)
    p.add_argument("--skip-tokens", type=int, required=True)
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--prefix", type=int, default=3072)
    p.add_argument("--cont", type=int, default=1024)
    p.add_argument("--tag", required=True)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--device", default="cuda:0")
    p = sub.add_parser("longval")
    p.add_argument("--cap", type=int, required=True, help="the fit's continuation (16384 for G2n8long)")
    p.add_argument("--max-len", type=int, required=True, help="the fit's context_len (24576 for G2n8long)")
    p.add_argument("--n-train", type=int, default=1280)
    p.add_argument("--n-heldout", type=int, default=100)
    p.add_argument("--rows", default="", help="held-out row positions (comma list; default all)")
    p.add_argument("--rollouts", nargs="*", default=None, help="on=<store file> off=<store file> (default: the "
                                                                  "fit's own KVT_POLICY_STORE files, by key)")
    p.add_argument("--generate", action="store_true", help="sample missing held-out rollouts (same seeds / cap)")
    p.add_argument("--tag", required=True)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--device", default="cuda:0")
    p = sub.add_parser("gendrift")
    p.add_argument("--cap", type=int, default=8192, help="own-trajectory cap: tail + turn tokens")
    p.add_argument("--tf-cap", type=int, default=16384, help="the fit whose natural turns are the TF trace (G2n8long)")
    p.add_argument("--tf-max-len", type=int, default=24576)
    p.add_argument("--n-train", type=int, default=1280)
    p.add_argument("--n-heldout", type=int, default=100)
    p.add_argument("--rows", default="", help="held-out row positions (default: every puzzle row + the 10 longest "
                                              "code and 10 longest AM-chat prompts)")
    p.add_argument("--rollouts", nargs="*", default=None)
    p.add_argument("--generate", action="store_true", help="sample missing TF (native) held-out rollouts")
    p.add_argument("--data", default=None, help="prompts-only row source (default reasoning:generic-selfstudy); e.g. "
                                                "reasoning:generic-kkfld-fresh with --n-train 0 --n-heldout 96")
    p.add_argument("--tag", required=True)
    p.add_argument("--arms", nargs="+", required=True)
    p.add_argument("--device", default="cuda:0")
    p = sub.add_parser("gdpair")
    p.add_argument("--tag", required=True)
    p.add_argument("--parent", required=True)
    p.add_argument("--child", required=True)
    p.add_argument("--lo", type=int, default=1024)
    p.add_argument("--hi", type=int, default=8192)
    p = sub.add_parser("gendsum")
    p.add_argument("--tag", required=True)
    p = sub.add_parser("longsum")
    p.add_argument("--tag", required=True)
    p = sub.add_parser("maptime")
    p.add_argument("--maps", nargs="+", required=True, help="name=path")
    p.add_argument("--tokens", type=int, default=8192)
    p.add_argument("--reps", type=int, default=5)
    p.add_argument("--suffix", default="", help="output file maptime_<tokens><suffix>.json")
    p.add_argument("--device", default="cuda:0")
    p = sub.add_parser("fusedcheck")
    p.add_argument("--maps", nargs="+", required=True, help="name=path")
    p.add_argument("--benches", nargs="+", default=["zebralogic", "deveval"])
    p.add_argument("--n", type=int, default=2, help="items per bench")
    p.add_argument("--tokens", type=int, default=512, help="teacher-forced response rows per item")
    p.add_argument("--device", default="cuda:0")
    p = sub.add_parser("proxy")
    p.add_argument("names", nargs="+")
    p = sub.add_parser("resolve", help="print the selected mapper file of a run config in a store root")
    p.add_argument("--rc", required=True)
    p.add_argument("--root", default="/root/r4/store")
    args = ap.parse_args(argv)
    if args.mode == "resolve":
        print(resolve(args.rc, Path(args.root)))
        return 0
    if args.mode == "valkl":
        valkl(args)
    elif args.mode == "longval":
        longval(args)
    elif args.mode == "longsum":
        longsum(args.tag)
    elif args.mode == "gendrift":
        gendrift(args)
    elif args.mode == "gdpair":
        gdpair(args)
    elif args.mode == "gendsum":
        gendsum(args.tag)
    elif args.mode == "maptime":
        maptime(args)
    elif args.mode == "fusedcheck":
        fusedcheck(args)
    elif args.mode == "proxy":
        proxy(args)
    elif args.mode == "tfx":
        tfx(args)
    elif args.mode == "r2curve":
        r2curve(args)
    else:
        summ(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
