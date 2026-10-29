"""fixmaps-gemma round 5: a residual MLP on the canonical Gemma-4-E4B -> Gemma-4-31B map's k_g (10 global layers).

Modes:
  select       streamed seeded selection of long DocMath NON-eval docs per context band (train / held-out), ids logged
  select_pool  the canonical stage-1 DocSet (generic pool; train / select = held-out) -> <root>/docs.json
  capture  per doc: MappedPrefix(native=("k_g",)).build as the eval does; x (map input), native k_g, canonical k_g of
           every --stride-th document row (head rows dropped), bf16, per (doc, layer) under --data
  train    per layer: y = W0 x + V gelu(U x + b1), V = 0 init, k_g MSE only, held-out early stopping; + ridge refit
  fold     merge the per-layer MLPs into one overlay file (kvt.maps.overlay)
  gains    R6: per-layer gain 1.25 * RMS(canon) / RMS(overlay) on the generic select docs -> --out gains.json
  gate     realised k_g error through the actual build with the overlay (no subsampling) + one-shot vs streamed build

    CUDA_VISIBLE_DEVICES=2 python scripts/fixg_r5_mlp.py capture --shard 0 --nshards 2
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch

PAIR = "gemma-4-e4b__gemma-4-31b"
MAP = "sup1k_tad_nu4_p128_tok"
KEY = "b8437603d47f1de5"
DIGEST = "c9fc4926a5bb48a8"
EVAL = "docmath@on"
BANDS = ((8000, 16000), (16000, 32000), (32000, 64000), (64000, 100000))
ROOT = Path("/root/kvt/fixg/r5g")   # set from --root
STRIDE = 8                          # set from --stride
POOL = "generic-mix-v4-gemma4"
STATS = "/root/kvt/stats/gemma-4-e4b__gemma-4-31b/6a6a4d28644c7945/record.json"


def fname(did: str) -> str:
    return did.replace(":", "_").replace("/", "_")


def emit(out, rec: dict) -> None:
    line = json.dumps(rec)
    if out is not None:
        out.write(line + "\n")
        out.flush()
    print(line[:800], flush=True)


def _ctx():
    from kvt.fit import config_context

    ctx = config_context((PAIR,), (MAP,))
    return ctx, ctx.evals.evals[EVAL], ctx.pairs[PAIR]


# ------------------------------------------------------------------------------------------------- select
def select(a) -> int:
    from kvt.config.load import load_model
    from kvt.evals.benches import bench as get_bench
    from kvt.evals.protocol import build_prompt, eval_items
    from kvt.models import registry

    ctx, spec, pair = _ctx()
    model = load_model(pair.receiver)
    tok = registry.load_tokenizer(model)
    items = eval_items(spec, get_bench(spec.bench), "eval", rules=ctx.rules)
    screen = set(Path(a.ids).read_text().split())
    ev = [it for it in items if it.id in screen]
    assert len(ev) == len(screen) == 60, (len(ev), len(screen))
    ev_docs, ev_heads = {it.doc for it in ev}, {it.context[:2000] for it in ev}
    order = list(range(len(items)))
    random.Random(0).shuffle(order)
    quota = {b: a.train + a.heldout for b in BANDS}
    got: dict[tuple[int, int], list[dict]] = {b: [] for b in BANDS}
    seen, scanned, skipped = set(), 0, {"eval_id": 0, "eval_doc": 0, "eval_prefix": 0, "dup_doc": 0, "band": 0}
    for i in order:
        if all(len(got[b]) >= quota[b] for b in BANDS):
            break
        it = items[i]
        scanned += 1
        why = ("eval_id" if it.id in screen else "eval_doc" if it.doc in ev_docs else
               "eval_prefix" if it.context[:2000] in ev_heads else "dup_doc" if it.doc in seen else None)
        if why:
            skipped[why] += 1
            continue
        p = build_prompt(spec, it, model, tok, qonly=False)
        band = next((b for b in BANDS if b[0] <= p.context_len < b[1]), None)
        if band is None or len(got[band]) >= quota[band]:
            skipped["band"] += 1
            continue
        seen.add(it.doc)
        got[band].append({"id": it.id, "doc": it.doc, "T": p.context_len, "band": f"{band[0]}-{band[1]}"})
    docs = []
    for b in BANDS:
        if len(got[b]) < quota[b]:
            print(f"WARNING band {b}: only {len(got[b])} of {quota[b]} docs in the whole set", flush=True)
        for j, d in enumerate(got[b]):
            d["split"] = "heldout" if j >= len(got[b]) - a.heldout else "train"
            docs.append(d)
    ids = {d["id"] for d in docs}
    assert not ids & screen and not {d["doc"] for d in docs} & ev_docs
    rec = {"scanned": scanned, "of": len(items), "skipped": skipped, "n_train": sum(d["split"] == "train" for d in docs),
           "n_heldout": sum(d["split"] == "heldout" for d in docs), "disjoint_from_eval": True, "docs": docs}
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "docs.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k != "docs"}), flush=True)
    return 0


def _pool():
    """(DocSet, raw prefix ids) of the canonical map's stage-1 docs (cached + deterministic)."""
    from kvt.data.corpora import raw_prefix, stage1_docs
    from kvt.fit import config_context, fit_inputs

    ctx = config_context((PAIR,), (MAP,))
    fi = fit_inputs(ctx, PAIR, MAP)
    ds = stage1_docs(fi.method.stage1.docs, fi.src, fi.tgt, fi.tok, ctx.rules.docs)
    assert ds.sha == fi.docs.sha, (ds.sha, fi.docs.sha)
    return ds, tuple(raw_prefix(fi.src, fi.tgt, fi.tok))


def select_pool(a) -> int:
    ds, prefix = _pool()
    assert POOL in str(ds.spec), ds.spec
    assert len(ds.train) == 200 and len(ds.select) == 32, (len(ds.train), len(ds.select))
    for d in (*ds.train, *ds.select):
        assert tuple(d.ids[:len(prefix)]) == prefix, d.id
    rec_sha = None
    try:
        rec_sha = json.loads(Path(STATS).read_text()).get("docs_sha")
    except OSError:
        pass
    if rec_sha is not None:
        assert ds.sha == rec_sha, (ds.sha, rec_sha)
    docs = [{"id": d.id, "family": d.family, "T": len(d.ids), "split": sp}
            for sp, part in (("train", ds.train), ("heldout", ds.select)) for d in part]
    fams: dict[str, int] = {}
    for d in docs:
        fams[str(d["family"])] = fams.get(str(d["family"]), 0) + 1
    rec = {"pool": POOL, "spec": str(ds.spec), "sha": ds.sha, "stats_docs_sha": rec_sha, "prefix": list(prefix),
           "n_train": len(ds.train), "n_heldout": len(ds.select), "families": fams,
           "T_min_max": [min(d["T"] for d in docs), max(d["T"] for d in docs)], "docs": docs}
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "docs.json").write_text(json.dumps(rec, indent=1))
    print(json.dumps({k: v for k, v in rec.items() if k != "docs"}), flush=True)
    return 0


# ------------------------------------------------------------------------------------------------- capture
def _load_hf(overlay: str | None = None):
    from kvt import paths
    from kvt.config.schema import BackendId, SpeedConfig
    from kvt.evals.base import ArmId
    from kvt.evals.run import load_arm
    from kvt.maps.artifact import SlotMap

    ctx, spec, pair = _ctx()
    sm0 = SlotMap.load(paths.hot(paths.map_file_rel(PAIR, KEY)))
    assert sm0.digest() == DIGEST
    del sm0
    kw = {}
    if overlay:
        from kvt.maps.overlay import overlay_label, overlay_sha

        sha = overlay_sha(overlay)
        kw = dict(label=overlay_label(f"map:{MAP}", sha), map_overlay=sha, map_overlay_path=overlay)
    arm = ArmId(kind="mapped", label=kw.pop("label", f"map:{MAP}"), model=pair.receiver,
                backend=BackendId(kind="hf"), source=pair.source, pair=PAIR, map_digest=DIGEST,
                map_dtype=spec.map_dtype, map_run_key=KEY, **kw)
    loaded = load_arm(spec, arm, pair, models=ctx.models, speed=SpeedConfig(prefill_chunk=8192), rules=ctx.rules,
                      devices=("cuda:0",))
    return ctx, spec, loaded


class Spy:
    """Records, per build, the k_g map inputs (SlotLayerMap.apply) and the mapped / native k_g rows (_put_native)."""

    def __init__(self, globals_: list[int]) -> None:
        import kvt.maps.bridge as bridge
        from kvt.maps.artifact import SlotLayerMap

        self.g = set(globals_)
        self.on = False
        self.xs: dict[int, list] = {}
        self.rows: dict[int, list] = {}
        self.start = 0
        self.keep = None   # callable(global row idx tensor) -> mask
        orig_apply, orig_put = SlotLayerMap.apply, bridge._put_native
        spy = self

        def apply(m, x, *, dtype):
            if spy.on and m.target_slot == "k_g":
                spy.xs.setdefault(m.target_layer, []).append(x.to(dtype))
            return orig_apply(m, x, dtype=dtype)

        def put(mapped, native, *args, **kw):
            if spy.on and "k_g" in mapped:
                n = None
                for i, x in enumerate(mapped["k_g"]):
                    if x is None or i not in spy.g:
                        continue
                    nat = native["k_g"][i]
                    nat = nat[:, int(nat.shape[1]) - int(x.shape[1]):]
                    xin = torch.cat(spy.xs.pop(i), dim=1)
                    assert xin.shape[1] == x.shape[1] == nat.shape[1], (i, xin.shape, x.shape, nat.shape)
                    n = int(x.shape[1])
                    idx = torch.arange(spy.start, spy.start + n, device=x.device)
                    sel = spy.keep(idx)
                    spy.rows.setdefault(i, []).append(
                        (xin[0][sel].to("cpu"), nat[0].to(x.device, torch.bfloat16)[sel].to("cpu"),
                         x[0][sel].to(torch.bfloat16).to("cpu"), spy.stats(i, idx, x[0], nat[0].to(x.device))))
                assert not any(spy.xs.values()), "k_g inputs without a put"
                if n is not None:
                    spy.start += n
            return orig_put(mapped, native, *args, **kw)

        SlotLayerMap.apply = apply
        bridge._put_native = put
        self.stats = lambda i, idx, x, nat: None

    def reset(self, keep) -> None:
        self.xs, self.rows, self.start, self.keep = {}, {}, 0, keep


def _prompts(spec, loaded, want: list[str]):
    from kvt.evals.benches import bench as get_bench
    from kvt.evals.protocol import build_prompt, eval_items, head_ids

    ctx, _, _ = _ctx()
    items = {it.id: it for it in eval_items(spec, get_bench(spec.bench), "eval", rules=ctx.rules)}
    for i in want:
        p = build_prompt(spec, items[i], loaded.model, loaded.tok, qonly=False)
        yield i, p, tuple(head_ids(spec, loaded.model, loaded.tok, p.thinking))


def _items(spec, loaded, meta: dict, want: list[str]):
    """(id, context ids, head ids) per wanted doc: pool docs (head = the raw prefix) or DocMath prompts."""
    if "pool" in meta:
        ds, prefix = _pool()
        assert ds.sha == meta["sha"], (ds.sha, meta["sha"])
        byid = {d.id: d for d in (*ds.train, *ds.select)}
        for i in want:
            yield i, tuple(byid[i].ids), prefix
    else:
        for i, p, head in _prompts(spec, loaded, want):
            yield i, tuple(p.ids[:p.context_len]), head


def capture(a) -> int:
    from safetensors.torch import save_file

    from kvt.evals.arms import MappedPrefix

    meta = json.loads((ROOT / "docs.json").read_text())
    docs = meta["docs"]
    mine = [d for j, d in enumerate(sorted(docs, key=lambda d: d["id"])) if j % a.nshards == a.shard]
    data = Path(a.data)
    data.mkdir(parents=True, exist_ok=True)
    out = open(ROOT / f"capture_{a.shard}.jsonl", "a")
    t0 = time.time()
    ctx, spec, loaded = _load_hf()
    src, dec = loaded.source, loaded.decoder
    full = sorted(dec.lay.full)
    emit(out, {"kind": "loaded", "secs": round(time.time() - t0), "global_layers": full, "docs": len(mine)})
    spy = Spy(full)
    byid = {d["id"]: d for d in mine}
    for did, ctx_ids, head in _items(spec, loaded, meta, [d["id"] for d in mine]):
        d = byid[did]
        if all((data / f"{fname(did)}.L{i}.safetensors").exists() for i in full):
            continue
        h0, T = len(head), len(ctx_ids)
        assert T == d["T"], (did, T, d["T"])
        norms: dict[int, list] = {}

        def stats(i, idx, x, nat, h0=h0, norms=norms):
            nn_ = nat.float().norm(dim=-1)
            norms.setdefault(i, []).append((float(nn_[idx < h0].sum()), int((idx < h0).sum()),
                                            float(nn_[(idx >= h0) & (idx < h0 + 8)].sum()),
                                            int(((idx >= h0) & (idx < h0 + 8)).sum()),
                                            float(nn_[idx >= h0 + 8].sum()), int((idx >= h0 + 8).sum())))

        spy.stats = stats
        spy.reset(lambda idx, h0=h0: (idx >= h0) & ((idx - h0) % STRIDE == 0))
        t1 = time.time()
        spy.on = True
        with torch.inference_mode():
            pre = MappedPrefix(key="x", ids=ctx_ids, source=src, slot_map=loaded.slot_map, map_dtype=spec.map_dtype,
                               head=head, native=("k_g",))
            cache = pre.build(dec, 8192)
        spy.on = False
        del cache
        torch.cuda.empty_cache()
        tb = time.time() - t1
        assert spy.start == T, (spy.start, T)
        rel, kept = {}, 0
        for i in full:
            xs, ns, cs, _ = zip(*spy.rows[i])
            x, n, c = torch.cat(xs), torch.cat(ns), torch.cat(cs)
            kept = int(x.shape[0])
            rel[i] = round(float((c.float() - n.float()).norm() / n.float().norm()), 4)
            save_file({"x": x.contiguous(), "nat": n.contiguous(), "can": c.contiguous()},
                      str(data / f"{fname(did)}.L{i}.safetensors"))
        nm = {}
        for i, v in norms.items():
            hs, hn, fs, fn, rs, rn = (sum(t[j] for t in v) for j in range(6))
            nm[i] = [round(hs / max(hn, 1) / (rs / rn), 3), round(fs / max(fn, 1) / (rs / rn), 3)]
        emit(out, {"kind": "doc", "id": did, "split": d["split"], "band": d.get("band", d.get("family")), "T": T, "head": h0,
                   "rows_kept": kept, "build_s": round(tb, 1), "save_s": round(time.time() - t1 - tb, 1),
                   "canon_rel_sub": rel, "norm_ratio_head_first8_vs_rest": nm})
    emit(out, {"kind": "done", "secs": round(time.time() - t0)})
    return 0


# ------------------------------------------------------------------------------------------------- train
def _layer_data(data: Path, docs: list[dict], layer: int, dev):
    from safetensors.torch import load_file

    x, n, c, owner = [], [], [], []
    for j, d in enumerate(docs):
        t = load_file(str(data / f"{fname(d['id'])}.L{layer}.safetensors"))
        x.append(t["x"]), n.append(t["nat"]), c.append(t["can"])
        owner.append(torch.full((t["x"].shape[0],), j, dtype=torch.int32))
    return (torch.cat(x).to(dev), torch.cat(n).to(dev), torch.cat(c).to(dev), torch.cat(owner).to(dev))


def _err(pred_f32, nat, rows=None) -> tuple[float, float]:
    """(uncentered |p - n| / |n|, centered |p - n| / |n - mean_rows(n)|) over all rows."""
    n = nat.float()
    d = (pred_f32 - n).pow(2).sum()
    return (float(d.sqrt() / n.norm()), float(d.sqrt() / (n - n.mean(0)).norm()))


def _chunks(N: int, bs: int):
    for s in range(0, N, bs):
        yield slice(s, min(s + bs, N))


class Mlp(torch.nn.Module):
    def __init__(self, d_in: int, h: int, d_out: int) -> None:
        super().__init__()
        self.up = torch.nn.Linear(d_in, h)
        self.down = torch.nn.Linear(h, d_out, bias=False)
        torch.nn.init.zeros_(self.down.weight)

    def forward(self, x):
        return self.down(torch.nn.functional.gelu(self.up(x)))


def train(a) -> int:
    meta = json.loads((ROOT / "docs.json").read_text())["docs"]
    tr = [d for d in meta if d["split"] == "train"]
    ho = [d for d in meta if d["split"] == "heldout"]
    data = Path(a.data)
    if a.smoke:   # code check on the docs captured so far: a few train / held-out docs, few steps
        have = [d for d in meta if (data / f"{fname(d['id'])}.L59.safetensors").exists()]
        tr, ho = have[:-1][:4], have[-1:]
        a.epochs, a.eval_every, a.warmup = 2, 10, 5
    diag = []
    if a.diag_root:   # eval-like DocMath held-out docs: reported only, never used for fitting or selection
        dmeta = json.loads((Path(a.diag_root) / "docs.json").read_text())["docs"]
        diag = [d for d in dmeta if d["split"] == "heldout"]
    out = open(ROOT / f"train_{a.tag}.jsonl", "a")
    dev = torch.device("cuda:0")
    (ROOT / "mlp").mkdir(parents=True, exist_ok=True)
    for layer in [int(x) for x in a.layers.split(",")]:
        t0 = time.time()
        torch.manual_seed(layer)
        X, Nn, C, _ = _layer_data(data, tr, layer, dev)
        Xh, Nh, Ch, Oh = _layer_data(data, ho, layer, dev)
        N, d_in = X.shape
        d_out = Nn.shape[1]
        mean = torch.zeros(d_in, device=dev, dtype=torch.float64)
        sq = torch.zeros(d_in, device=dev, dtype=torch.float64)
        for s in _chunks(N, 65536):
            xf = X[s].double()
            mean += xf.sum(0)
            sq += xf.pow(2).sum(0)
        mean /= N
        std = (sq / N - mean.pow(2)).clamp_min(0).sqrt()
        std_floor = float(std[std > 0].median()) * a.std_floor
        std = std.clamp_min(std_floor).float()
        mean = mean.float()
        cen = mean if a.center else torch.zeros_like(mean)
        scale = float(Nn.float().pow(2).mean().sqrt())
        R = (Nn.float() - C.float()) / scale                    # target residual, scaled
        Rh = (Nh.float() - Ch.float()) / scale
        can_tr, can_ho = _err(C.float(), Nn), _err(Ch.float(), Nh)
        emit(out, {"kind": "data", "layer": layer, "rows_train": N, "rows_heldout": int(Xh.shape[0]), "d_in": d_in,
                   "load_s": round(time.time() - t0, 1), "rms_native": scale,
                   "abs_mean_over_std_p50_p99_max": [round(float(v), 2) for v in torch.quantile(
                       (mean.abs() / std).float(), torch.tensor([.5, .99], device=dev)).tolist()]
                   + [round(float((mean.abs() / std).max()), 1)],
                   "canon_train": can_tr, "canon_heldout": can_ho})

        # ridge refit of the same residual on the same rows (diagnostic; centered, closed form)
        A = torch.zeros(d_in, d_in, device=dev, dtype=torch.float64)
        B = torch.zeros(d_in, d_out, device=dev, dtype=torch.float64)
        rmean = R.mean(0).double()
        for s in _chunks(N, 16384):   # fp32 GEMMs (no TF32) summed in fp64; B300 fp64 GEMMs are slow
            xc = X[s].float() - mean
            A += (xc.T @ xc).double()
            B += (xc.T @ (R[s] - rmean.float())).double()
        lam = 1e-4 * float(torch.diagonal(A).sum()) / d_in
        A.diagonal().add_(lam)
        Wl = torch.linalg.solve(A, B).float()
        del A, B

        def lin(x):
            return ((x.float() - mean) @ Wl + rmean.float()) * scale

        lin_ho = _err(torch.cat([Ch[s].float() + lin(Xh[s]) for s in _chunks(Xh.shape[0], 32768)]), Nh)
        lin_tr = _err(torch.cat([C[s].float() + lin(X[s]) for s in _chunks(N, 32768)]), Nn)

        mlp = Mlp(d_in, a.hidden, d_out).to(dev)
        opt = torch.optim.AdamW(mlp.parameters(), lr=a.lr, weight_decay=a.wd)
        spe = math.ceil(N / a.bs)
        total = spe * a.epochs

        def lr_at(step):
            if step < a.warmup:
                return (step + 1) / a.warmup
            return 0.5 * (1 + math.cos(math.pi * min(1.0, (step - a.warmup) / max(1, total - a.warmup))))

        sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

        def predict(x):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                return mlp((x.float() - cen) / std).float()

        def heldout() -> float:
            with torch.no_grad():
                d = sum(float((predict(Xh[s]) - Rh[s]).pow(2).sum()) for s in _chunks(Xh.shape[0], 32768))
            return math.sqrt(d) * scale / float(Nh.float().norm())   # = uncentered rel error of can + mlp

        best, best_step, bad, step, hist = heldout(), 0, 0, 0, []
        best_state = {k: v.detach().clone() for k, v in mlp.state_dict().items()}
        done = False
        for ep in range(a.epochs):
            perm = torch.randperm(N, device=dev)
            run = 0.0
            for s in _chunks(N, a.bs):
                idx = perm[s]
                loss = (predict(X[idx]) - R[idx]).pow(2).mean()
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()
                step += 1
                run += float(loss.detach())
                if step % a.eval_every == 0:
                    h = heldout()
                    hist.append([step, round(h, 4)])
                    if h < best - 1e-5:
                        best, best_step, bad = h, step, 0
                        best_state = {k: v.detach().clone() for k, v in mlp.state_dict().items()}
                    else:
                        bad += 1
                    if bad >= a.patience:
                        done = True
                        break
            emit(out, {"kind": "epoch", "layer": layer, "epoch": ep, "step": step, "train_loss": run / spe,
                       "heldout_rel": hist[-1][1] if hist else None, "best": round(best, 4), "best_step": best_step})
            if done:
                break
        mlp.load_state_dict(best_state)
        with torch.no_grad():
            mlp_ho = _err(torch.cat([Ch[s].float() + predict(Xh[s]) * scale for s in _chunks(Xh.shape[0], 32768)]), Nh)
            mlp_tr = _err(torch.cat([C[s].float() + predict(X[s]) * scale for s in _chunks(N, 32768)]), Nn)
            # fold: U' = U / std, b1' = b1 - (cen / std) U, V' = V * scale; [d_in, h] / [h, d_out] layout
            U = mlp.up.weight.detach().float().T                       # [d_in, h]
            Uf = U / std[:, None]
            b1f = mlp.up.bias.detach().float() - (cen / std) @ U
            Vf = mlp.down.weight.detach().float().T * scale            # [h, d_out]
            from kvt.maps.artifact import MlpResidual

            res = MlpResidual(up=Uf, b1=b1f, down=Vf, activation="gelu_erf")
            # the eval's numerics: SlotLayerMap.apply adds res(x, bf16) to the bf16 W0 x
            fold_ho = _err(torch.cat([(Ch[s] + res(Xh[s], torch.bfloat16)).float()
                                      for s in _chunks(Xh.shape[0], 32768)]), Nh)
            per_doc = {}
            for j, d in enumerate(ho):
                m = Oh == j
                per_doc[d["id"]] = {"canon": _err(Ch[m].float(), Nh[m])[0],
                                    "mlp_fold_bf16": _err((Ch[m] + res(Xh[m], torch.bfloat16)).float(), Nh[m])[0]}
            dg = None
            if diag:
                Xd, Nd, Cd, Od = _layer_data(Path(a.diag_root) / "data", diag, layer, dev)
                cat = lambda f: torch.cat([f(s) for s in _chunks(Xd.shape[0], 32768)])  # noqa: E731
                dg = {"rows": int(Xd.shape[0]), "canon": _err(Cd.float(), Nd),
                      "linear": _err(cat(lambda s: Cd[s].float() + lin(Xd[s])), Nd),
                      "mlp": _err(cat(lambda s: Cd[s].float() + predict(Xd[s]) * scale), Nd),
                      "mlp_fold_bf16": _err(cat(lambda s: (Cd[s] + res(Xd[s], torch.bfloat16)).float()), Nd),
                      "per_doc": {d["id"]: {"T": d["T"], "canon": _err(Cd[Od == j].float(), Nd[Od == j])[0],
                                            "mlp_fold_bf16": _err((Cd[Od == j] + res(Xd[Od == j], torch.bfloat16))
                                                                  .float(), Nd[Od == j])[0]}
                                  for j, d in enumerate(diag)}}
                del Xd, Nd, Cd, Od
        del Wl
        if not a.smoke:
            torch.save({"up": Uf.cpu(), "b1": b1f.cpu(), "down": Vf.cpu()}, ROOT / "mlp" / f"L{layer}.pt")
        emit(out, {"kind": "layer", "layer": layer, "secs": round(time.time() - t0), "best_step": best_step,
                   "best_epoch": round(best_step / spe, 2), "steps": step, "steps_per_epoch": spe, "hist": hist,
                   "canon_ho": can_ho, "linear_ho": lin_ho, "mlp_ho": mlp_ho, "mlp_fold_bf16_ho": fold_ho,
                   "canon_tr": can_tr, "linear_tr": lin_tr, "mlp_tr": mlp_tr, "per_doc_ho": per_doc, "diag_docmath": dg,
                   "lam": lam, "std_floor": std_floor, "center": bool(a.center)})
        del X, Nn, C, Xh, Nh, Ch, R, Rh, mlp, opt, best_state
        torch.cuda.empty_cache()
    return 0


def fold(a) -> int:
    from kvt.maps.artifact import MlpResidual
    from kvt.maps.overlay import save_overlay

    mlps = {}
    for f in sorted((ROOT / "mlp").glob("L*.pt")):
        t = torch.load(f)
        mlps[(int(f.stem[1:]), "k_g")] = MlpResidual(up=t["up"], b1=t["b1"], down=t["down"], activation="gelu_erf")
    assert len(mlps) == 10, sorted(mlps)
    (ROOT / "overlay").mkdir(parents=True, exist_ok=True)
    tmp = ROOT / "overlay" / "tmp.safetensors"
    sha = save_overlay(tmp, mlps, DIGEST)
    dst = ROOT / "overlay" / f"{sha}.safetensors"
    tmp.rename(dst)
    params = sum(m.up.numel() + m.b1.numel() + m.down.numel() for m in mlps.values())
    print(json.dumps({"overlay": str(dst), "sha": sha, "layers": sorted(k[0] for k in mlps), "params": params,
                      "bytes": dst.stat().st_size}), flush=True)
    return 0


# ------------------------------------------------------------------------------------------------- gains
def gains(a) -> int:
    """R6 per-layer map-side gain on the GENERIC select docs only (split heldout of <root>/docs.json): per global layer
    g_l = target * RMS(canon) / RMS(overlay), the rows of all select docs pooled, overlay = the folded bf16 overlay as the
    eval applies it (can + res(x, bf16)). So the overlay arm's mapped-key RMS equals the control's (canonical x target)
    on generic data. Also logs RMS(pred) / RMS(native) for both (the norm_diag.txt 'select' rows)."""
    from kvt.maps.overlay import load_overlay

    meta = json.loads((ROOT / "docs.json").read_text())["docs"]
    ho = [d for d in meta if d["split"] == "heldout"]
    assert len(ho) == 32, len(ho)
    mlps, _ = load_overlay(Path(a.overlay))
    dev = torch.device("cuda:0")
    data = Path(a.data) if a.data else ROOT / "data"
    out, rec = open(ROOT / "gains.jsonl", "a"), {}
    for layer in sorted(k[0] for k in mlps):
        res = mlps[(layer, "k_g")]
        res = type(res)(up=res.up.to(dev), b1=res.b1.to(dev), down=res.down.to(dev), activation=res.activation)
        Xh, Nh, Ch, _ = _layer_data(data, ho, layer, dev)
        ss = {"can": 0.0, "ovl": 0.0, "nat": 0.0}
        for s in _chunks(Xh.shape[0], 32768):
            ss["can"] += float(Ch[s].double().pow(2).sum())
            ss["ovl"] += float((Ch[s] + res(Xh[s], torch.bfloat16)).double().pow(2).sum())
            ss["nat"] += float(Nh[s].double().pow(2).sum())
        n = Xh.shape[0] * Ch.shape[1]
        rms = {k: math.sqrt(v / n) for k, v in ss.items()}
        g = a.target * rms["can"] / rms["ovl"]
        rec[str(layer)] = g
        emit(out, {"kind": "gain", "layer": layer, "rows": int(Xh.shape[0]), "docs": len(ho), "rms": rms,
                   "canon_over_native": rms["can"] / rms["nat"], "overlay_over_native": rms["ovl"] / rms["nat"],
                   "gain": g, "target": a.target})
        del Xh, Nh, Ch
        torch.cuda.empty_cache()
    dst = Path(a.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps({"target": a.target, "overlay": a.overlay, "split": "heldout (generic select docs)",
                               "docs_sha": json.loads((ROOT / "docs.json").read_text()).get("sha"),
                               "gains": rec, "gains_r4": {k: round(v, 4) for k, v in rec.items()}}, indent=1))
    print(json.dumps(rec), flush=True)
    return 0


# ------------------------------------------------------------------------------------------------- gate
def gate(a) -> int:
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    from kvt.evals.arms import MappedPrefix
    from kvt.models.gemma4 import GEMMA_IMPL

    meta = json.loads((ROOT / "docs.json").read_text())
    ho = [d for d in meta["docs"] if d["split"] == "heldout"]
    dmeta = json.loads((Path(a.diag_root) / "docs.json").read_text())
    dho = sorted([d for d in dmeta["docs"] if d["split"] == "heldout"], key=lambda d: d["T"])
    out = open(ROOT / "gate.jsonl", "a")
    t0 = time.time()
    ctx, spec, loaded = _load_hf(a.overlay)
    src, dec = loaded.source, loaded.decoder
    full = sorted(dec.lay.full)
    sm = loaded.slot_map
    w_macs = sum(m.d_in * m.d_out for m in sm.layers)
    mlp_macs = sum(m.mlp.up.numel() + m.mlp.down.numel() for m in sm.layers if m.mlp is not None)
    emit(out, {"kind": "loaded", "secs": round(time.time() - t0), "map_macs_per_token": w_macs,
               "mlp_macs_per_token": mlp_macs, "extra": round(mlp_macs / w_macs, 4)})
    from dataclasses import replace

    base = replace(sm, layers=tuple(replace(m, mlp=None) for m in sm.layers))
    # 1) realised k_g error through the actual build, every row (head rows excluded and included), canonical vs
    #    overlay: 2 generic select docs, then the mid / longest DocMath diagnostic docs
    spy = Spy(full)
    pairs = [(meta, [ho[0]["id"], ho[len(ho) // 2]["id"]], "select"),
             (dmeta, [dho[len(dho) // 2]["id"], dho[-1]["id"]], "docmath_diag")]
    runs = [(kind, did, ctx_ids, head, lab, m_) for mt, want, kind in pairs
            for did, ctx_ids, head in _items(spec, loaded, mt, want)
            for lab, m_ in (("canon", base), ("overlay", sm))]
    for kind, did, ctx_ids, head, lab, m_ in runs:
        h0 = len(head)
        acc: dict[int, list] = {}

        def stats(i, idx, x, nat, h0=h0, acc=acc):
            m = idx >= h0
            xf, nf = x.float(), nat.float()
            v = acc.setdefault(i, [0.0, 0.0, 0.0, 0.0])
            v[0] += float((xf[m] - nf[m]).pow(2).sum())
            v[1] += float(nf[m].pow(2).sum())
            v[2] += float((xf - nf).pow(2).sum())
            v[3] += float(nf.pow(2).sum())

        spy.stats = stats
        spy.reset(lambda idx: idx < 0)
        spy.on = True
        with torch.inference_mode():
            cache = MappedPrefix(key="x", ids=ctx_ids, source=src, slot_map=m_, map_dtype=spec.map_dtype,
                                 head=head, native=("k_g",)).build(dec, 8192)
        spy.on = False
        del cache
        torch.cuda.empty_cache()
        rel = {i: round(math.sqrt(v[0] / v[1]), 4) for i, v in sorted(acc.items())}
        rel_all = {i: round(math.sqrt(v[2] / v[3]), 4) for i, v in sorted(acc.items())}
        emit(out, {"kind": "realised", "set": kind, "map": lab, "id": did, "T": len(ctx_ids), "rel_doc_rows": rel,
                   "rel_all_rows": rel_all, "mean_doc_rows": round(sum(rel.values()) / len(rel), 4)})
    # 2) one-shot vs streamed build with the overlay vs the canonical map: cached keys / values per layer
    orig = ALL_ATTENTION_FUNCTIONS[GEMMA_IMPL]
    st: dict = {"on": False, "kv": {}}

    def wrapper(module, query, key, value, attention_mask, *args, **kw):
        if st["on"]:
            st["kv"][module.layer_idx] = (key[0].detach().to("cpu"), value[0].detach().to("cpu"))
        return orig(module, query, key, value, attention_mask, *args, **kw)

    ALL_ATTENTION_FUNCTIONS.register(GEMMA_IMPL, wrapper)
    dev = dec.input_device
    for did, p, head in _prompts(spec, loaded, [dho[0]["id"]]):
        ctx_ids, q = tuple(p.ids[:p.context_len]), list(p.ids[p.context_len:])
        T, hd = len(ctx_ids), len(head)
        kv = {}
        with torch.inference_mode():
            for lab, m, chunk in (("canon", base, None), ("over", sm, None), ("over_stream", sm, 8192)):
                cache = MappedPrefix(key="x", ids=ctx_ids, source=src, slot_map=m, map_dtype=spec.map_dtype,
                                     head=head).build(dec, chunk)
                st["on"], st["kv"] = True, {}
                dec.forward(torch.tensor([q[:1]], device=dev), cache, position_ids=torch.tensor([[T]], device=dev))
                st["on"] = False
                kv[lab] = st["kv"]
                del cache
                torch.cuda.empty_cache()
        res = {}
        for li in sorted(kv["canon"]):
            kc, ko, ks = (kv[x][li][0].float() for x in ("canon", "over", "over_stream"))
            vc, vo = kv["canon"][li][1].float(), kv["over"][li][1].float()
            if li in full:
                res[li] = {"stream_vs_oneshot_k_rel": round(float((ks[:, :T] - ko[:, :T]).norm() / ko[:, :T].norm()), 6),
                           "over_vs_canon_k_rel": round(float((ko[:, hd:T] - kc[:, hd:T]).norm() / kc[:, hd:T].norm()), 4),
                           "head_rows_equal_canon": bool(torch.equal(ko[:, :hd], kc[:, :hd])),
                           "head_rows_equal_stream": bool(torch.equal(ks[:, :hd], kc[:, :hd]))}
            else:
                n = min(kc.shape[1], ko.shape[1]) - 1     # the question token's own row differs (it sees new keys)
                res[li] = {"k_rel": float((ko[:, :n] - kc[:, :n]).norm() / kc[:, :n].norm()),
                           "k_equal": bool(torch.equal(ko[:, :n], kc[:, :n])),
                           "v_equal": bool(torch.equal(vo[:, :n], vc[:, :n])),
                           "stream_k_equal": bool(torch.equal(kv["over_stream"][li][0][:, :n].float(), kc[:, :n]))}
        g, s = [res[i] for i in full], [v for i, v in res.items() if i not in full]
        emit(out, {"kind": "builds", "id": did, "T": T, "head": hd,
                   "stream_vs_oneshot_k_rel_max": max(x["stream_vs_oneshot_k_rel"] for x in g),
                   "over_vs_canon_k_rel": [x["over_vs_canon_k_rel"] for x in g],
                   "head_rows_native": all(x["head_rows_equal_canon"] and x["head_rows_equal_stream"] for x in g),
                   "sliding_equal": all(x["k_equal"] and x["v_equal"] and x["stream_k_equal"] for x in s),
                   "per_layer": res})
    emit(out, {"kind": "done", "secs": round(time.time() - t0)})
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("select", "select_pool", "capture", "train", "fold", "gate", "gains"))
    ap.add_argument("--root", default="/root/kvt/fixg/r5g")
    ap.add_argument("--stride", type=int, default=8)
    ap.add_argument("--diag-root", default="")
    ap.add_argument("--ids", default="/root/kvt/fixg/screen20_docmath_ids.txt")
    ap.add_argument("--data", default="")
    ap.add_argument("--train", type=int, default=16)
    ap.add_argument("--heldout", type=int, default=2)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    ap.add_argument("--layers", default="")
    ap.add_argument("--tag", default="0")
    ap.add_argument("--hidden", type=int, default=4096)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--bs", type=int, default=8192)
    ap.add_argument("--warmup", type=int, default=200)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--center", type=int, default=1)
    ap.add_argument("--std-floor", type=float, default=1e-3)
    ap.add_argument("--overlay", default="")
    ap.add_argument("--smoke", type=int, default=0)
    ap.add_argument("--target", type=float, default=1.25)
    ap.add_argument("--out", default="/root/kvt/fixg/r6/gains.json")
    a = ap.parse_args()
    global ROOT, STRIDE
    ROOT, STRIDE = Path(a.root), a.stride
    a.data = a.data or str(ROOT / "data")
    return {"select": select, "select_pool": select_pool, "capture": capture, "train": train, "fold": fold, "gate": gate, "gains": gains}[a.mode](a)


if __name__ == "__main__":
    raise SystemExit(main())
