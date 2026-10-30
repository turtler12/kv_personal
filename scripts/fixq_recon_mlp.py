"""fixq R5: the nonlinear reconstruction ceiling on Qwen3.8-27B's 32 attention slots (k, v of layers 3, 7, ..., 63).

Each slot map of the canonical s2 map ``sup1k_s2_tok`` becomes ``y = x @ W0 + MLP(x)``: W0 = s2's own W (frozen), x
the slot's unchanged input (2 source attention k or v layers + the tok block, d_in 7168), MLP = 7168 -> H -> GELU ->
H -> GELU -> 1024 with the last layer zero-initialised (step 0 = s2). Loss: pure slot reconstruction MSE vs the
receiver's native slot rows, no KL. Every other slot map stays bit-identical to s2. ``--docs bench`` writes
``sup1k_s2_tok_rmlp16`` (gsminf eval-split prompts); ``--docs stage1`` writes ``sup1k_s2_tok_rmlp16g`` (GENERIC: the
canonical stage-1 DocSet s2 was fit on; 200 train docs fit, 32 select docs early-stop; position-0 sink row dropped).

Subcommands (all on the pod, one GPU each via CUDA_VISIBLE_DEVICES; --docs before the subcommand):
  capture --rank r --world 2   bench: long gsminf@on eval-split prompts (NOT the screen items, NOT the gate prompts);
                               stage1: the s2 stage-1 DocSet (train -> fit, select -> early stop).
                               per item the source slot rows + tok block, the s2 map's bf16 output and the receiver's
                               native k / v (attn_refine.capture_doc, 4096-row chunks) -> residual r = native - s2(x).
  smoke                        1 gate prompt: the capture's s2 NRMSE per layer must equal gate_s2.json's.
  train --group g              16 slots per GPU (g 0: layers 3-31, g 1: 35-63), bmm over slots; plus the closed-form
                               linear refit (ridge toward W0 on the same rows) as a side column.
  write                        build + save the map under the recipe's run key, record, assert other slots identical.
"""
from __future__ import annotations

import argparse
import json
import math
import random
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch
import torch.nn.functional as F

PAIR = "qwen3.5-4b__qwen3.8-27b"
BASE, NEW = "sup1k_s2_tok", "sup1k_s2_tok_rmlp16"
ROOT = Path("/root/kvt/fixq/r5/rmlp")
CAP = ROOT / "cap"
GATE = Path("/root/kvt/fixq/r5/gate_s2.json")
SCREEN = Path("/root/kvt/fixq/screen20_ids.txt")
CTX_BANDS = ((8192, 16384), (16384, 32768), (32768, 60000))
N_TRAIN = (40, 40, 40)
N_ES = (3, 3, 2)
ROW_FRAC = 0.25
ES_ROW_FRAC: float | None = None          # bench: early-stop items whole
DOCS = "bench"
NEW_G = "sup1k_s2_tok_rmlp16g"
NEW_LIN_G = "sup1k_s2_tok_rlin16g"
N_DOCS_G = (200, 32)
CHUNK = 4096
LAYER_BANDS = {"3-27": range(3, 28), "31-55": range(31, 56), "59-63": range(59, 64)}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def context():  # noqa: ANN201
    from kvt.evals.benches import bench
    from kvt.evals.protocol import eval_items, head_ids
    from kvt.fit import config_context
    from kvt.models import registry
    from kvt.pipeline.steps import pair_items_of

    ctx = config_context((PAIR,), (BASE,))
    spec, pair = ctx.evals.evals["gsminf@on"], ctx.pairs[PAIR]
    tok = registry.load_tokenizer(ctx.models[pair.receiver])
    keep = set(pair_items_of(ctx, spec, PAIR, 20)[0])
    if SCREEN.exists():
        screen = {s.strip() for s in SCREEN.read_text().split() if s.strip()}
        assert screen == keep, (len(screen), len(keep), len(screen & keep))
    gate = {r["id"] for r in json.loads(GATE.read_text())["rows"]}
    items = list(eval_items(spec, bench(spec.bench), "eval", rules=ctx.rules))
    head = head_ids(spec, ctx.models[pair.receiver], tok, True)
    return ctx, spec, pair, tok, items, keep, gate, head


def select(spec, pair, ctx, tok, items, keep, gate):  # noqa: ANN001, ANN201
    """Seeded (1) shuffle of eval-split items minus screen minus gate; stream by context band into train / early-stop
    quotas. Returns [(split, band, item id, ids)]."""
    from kvt.evals.protocol import build_prompt

    pool = sorted(it.id for it in items if it.id not in keep and it.id not in gate)
    random.Random(1).shuffle(pool)
    by_id = {it.id: it for it in items}
    tr: dict[int, list] = {b: [] for b in range(3)}
    es: dict[int, list] = {b: [] for b in range(3)}
    seen = 0
    for iid in pool:
        seen += 1
        p = build_prompt(spec, by_id[iid], ctx.models[pair.receiver], tok, qonly=False)
        n = p.context_len
        for b, (lo, hi) in enumerate(CTX_BANDS):
            if lo <= n < hi:
                if len(tr[b]) < N_TRAIN[b]:
                    tr[b].append((iid, tuple(p.ids[:n])))
                elif len(es[b]) < N_ES[b]:
                    es[b].append((iid, tuple(p.ids[:n])))
        if all(len(tr[b]) >= N_TRAIN[b] and len(es[b]) >= N_ES[b] for b in range(3)):
            break
    log(f"select: streamed {seen} of {len(pool)} pool items; train {[len(v) for v in tr.values()]}, "
        f"es {[len(v) for v in es.values()]}")
    out = [("train", b, i, ids) for b in range(3) for i, ids in tr[b]]
    out += [("es", b, i, ids) for b in range(3) for i, ids in es[b]]
    return out


def stage1_select():  # noqa: ANN201
    """GENERIC rows: the canonical stage-1 DocSet s2 was fit on (train -> fit, select -> early stop); no eval item.
    Returns (ctx, pair, h0, [(split, 0, doc id, ids)], docs sha)."""
    from kvt import paths
    from kvt.fit import config_context, fit_inputs
    from kvt.models.chat import seq_prefix_ids

    ctx = config_context((PAIR,), (BASE,))
    fi = fit_inputs(ctx, PAIR, BASE)
    assert fi.run_key == "bde6c40991a72115", fi.run_key
    docs = fi.docs
    assert (len(docs.train), len(docs.select)) == N_DOCS_G, (len(docs.train), len(docs.select))
    s2rec = json.loads(paths.hot(paths.map_record_rel(PAIR, fi.run_key)).read_text())
    assert docs.sha == s2rec["docs_sha"], (docs.sha, s2rec["docs_sha"])
    pair = ctx.pairs[PAIR]
    h0 = max(1, len(seq_prefix_ids(ctx.models[pair.source], fi.tok)))
    sel = [("train", 0, d.id, tuple(d.ids)) for d in docs.train] + [("es", 0, d.id, tuple(d.ids)) for d in docs.select]
    log(f"stage1 select: {docs.spec} sha {docs.sha}: train {len(docs.train)} / select {len(docs.select)} docs, "
        f"ctx {sorted({len(d.ids) for d in (*docs.train, *docs.select)})}, h0 {h0}")
    return ctx, pair, h0, sel, docs.sha


def load_models(ctx, pair, dev: str):  # noqa: ANN001, ANN201
    from kvt.config.schema import SpeedConfig
    from kvt.maps import tokfeat
    from kvt.models import registry
    from kvt.models.base import Placement

    speed = SpeedConfig(prefill_chunk=CHUNK)
    src = registry.load(ctx.models[pair.source], Placement((dev,)), speed=speed)
    tokfeat.enable(src, "embed_t_tm1")
    tgt = registry.load(ctx.models[pair.receiver], Placement((dev,)), speed=speed)
    return src, tgt


def base_map():  # noqa: ANN201
    from kvt import paths
    from kvt.fit import config_context, fit_inputs, map_ref
    from kvt.maps.artifact import SlotMap

    ctx = config_context((PAIR,), (BASE,))
    rk = fit_inputs(ctx, PAIR, BASE).run_key
    ref = map_ref(ctx.pairs[PAIR], rk)
    assert ref is not None and rk == "bde6c40991a72115", (rk, ref)
    m = SlotMap.load(paths.hot(paths.map_file_rel(PAIR, rk)))
    assert m.digest() == ref[1]
    return m, rk, ref[1]


def attn_slots(base, tgt=None):  # noqa: ANN001, ANN201
    """The 32 attention slot maps sorted by (layer, slot k < v)."""
    ms = sorted((m for m in base.layers if m.target_slot in ("k", "v") and m.target_layer % 4 == 3),
                key=lambda m: (m.target_layer, m.target_slot))
    assert len(ms) == 32 and [m.target_layer for m in ms[::2]] == list(range(3, 64, 4))
    if tgt is not None:
        assert [m.target_layer for m in ms[::2]] == list(tgt.attn_layers)
    for m in ms:
        assert m.x_mean is None and m.y_mean is None and m.mlp is None and m.d_in == 7168 and m.d_out == 1024
    return ms


def capture_item(src, tgt, ids, slots, emb, geo, h0: int, frac: float | None, seed: int, dev: str):  # noqa: ANN001
    """Rows of one prompt: (tok [N, 5120], src {(l, s): [N, 1024]}, res [N, 32, 1024], nat stats, the selected rows)."""
    from kvt.methods import attn_refine as ar

    T = len(ids)
    src_inputs = sorted({i for m in slots for i in m.inputs})
    layers = sorted({m.target_layer for m in slots})
    doc, _ = ar.capture_doc(src, tgt, ids, src_inputs=src_inputs, layers=layers, qpos=torch.tensor([T - 1]),
                            chunk=CHUNK, geo=geo, keep_native=True, store=dev)
    rows = torch.arange(h0, T)
    if frac is not None:
        g = torch.Generator().manual_seed(seed)
        rows = rows[torch.randperm(len(rows), generator=g)[: int(round(frac * len(rows)))]].sort().values
    rd = rows.to(dev)
    tokb = ar.token_block(doc, emb, torch.device(dev))
    out_src = {k: v[rd].to(torch.bfloat16) for k, v in doc.src.items()}
    res, nat_sum, nat_sq, err_sq = [], [], [], []
    with torch.no_grad():
        for m in slots:
            X = ar.doc_features(doc, m, tokb, torch.device(dev))[rd]
            y_map = m.apply(X[None], dtype=torch.bfloat16)[0].float()
            nat = doc.nat[(m.target_layer, m.target_slot)][rd].float()
            r = nat - y_map
            res.append(r.to(torch.bfloat16))
            nat_sum.append(nat.double().sum(0))
            nat_sq.append(nat.double().pow(2).sum())
            err_sq.append(r.double().pow(2).sum())
    stats = {"n": len(rows), "nat_sum": torch.stack(nat_sum).cpu(), "nat_sq": torch.stack(nat_sq).cpu(),
             "err_sq": torch.stack(err_sq).cpu()}
    return tokb[rd].to(torch.bfloat16), out_src, torch.stack(res, 1), stats, doc


def cmd_capture(a) -> int:  # noqa: ANN001
    from kvt.maps import tokfeat
    from kvt.methods import attn_refine as ar

    dev = "cuda:0"
    extra: dict = {}
    if DOCS == "stage1":
        ctx, pair, h0, sel, sha = stage1_select()
        extra = {"docs": f"generic-mix-v4-qwen3.8 stage-1 DocSet {sha}", "docs_sha": sha}
    else:
        ctx, spec, pair, tok, items, keep, gate, head = context()
        h0 = len(head)
        sel = select(spec, pair, ctx, tok, items, keep, gate)
    CAP.mkdir(parents=True, exist_ok=True)
    if a.rank == 0:
        (ROOT / "items.json").write_text(json.dumps(
            {"h0": h0, **extra,
             "items": [{"split": s, "band": b, "id": i, "ctx": len(ids)} for s, b, i, ids in sel]}, indent=1))
    sink: list = []
    mine = sel[a.rank::a.world]
    t0 = time.time()
    base, _, _ = base_map()
    slots = [m for m in attn_slots(base)]
    slots_dev = [m for m in base.to(dev, torch.bfloat16).layers
                 if m.target_slot in ("k", "v") and m.target_layer % 4 == 3]
    slots_dev = sorted(slots_dev, key=lambda m: (m.target_layer, m.target_slot))
    assert [(m.target_layer, m.target_slot) for m in slots_dev] == [(m.target_layer, m.target_slot) for m in slots]
    del base
    log(f"rank {a.rank}: {len(mine)} items; base map in {time.time() - t0:.0f}s")
    src, tgt = load_models(ctx, pair, dev)
    attn_slots_check = [m.target_layer for m in slots[::2]]
    assert attn_slots_check == list(tgt.attn_layers), (attn_slots_check, tgt.attn_layers)
    geo = ar.receiver_geometry(tgt)
    emb = tokfeat.table(src).detach().to(dev)
    for split in ("train", "es"):
        acc: dict = {"tok": [], "src": {}, "res": [], "ids": [], "n": [], "nat_sum": 0, "nat_sq": 0, "err_sq": 0}
        for k, (s, b, iid, ids) in enumerate(mine):
            if s != split:
                continue
            t1 = time.time()
            seed = 1000 + sel.index((s, b, iid, ids))
            tk, sr, res, st, doc = capture_item(src, tgt, ids, slots_dev, emb, geo, h0,
                                                ROW_FRAC if split == "train" else ES_ROW_FRAC, seed, dev)
            if split == "train" and len(sink) < 2:   # sink note: native position-0 row norm vs the rest of the doc
                r = {"id": iid, "ratio": {}}
                for (l, s_), nat in sorted(doc.nat.items()):
                    nrm = nat.float().reshape(nat.shape[0], -1).norm(dim=-1)
                    r["ratio"][f"{l}.{s_}"] = round(float(nrm[0] / nrm[1:].mean()), 4)
                sink.append(r)
                log(f"sink {iid}: |row0| / mean |row 1..| " + " ".join(f"{k} {v:.2f}" for k, v in r["ratio"].items()))
            del doc
            acc["tok"].append(tk.cpu())
            for key, v in sr.items():
                acc["src"].setdefault(f"{key[0]}.{key[1]}", []).append(v.cpu())
            acc["res"].append(res.cpu())
            acc["ids"].append(iid)
            acc["n"].append(st["n"])
            for f in ("nat_sum", "nat_sq", "err_sq"):
                acc[f] = acc[f] + st[f]
            torch.cuda.empty_cache()
            log(f"rank {a.rank} {split} {len(acc['ids'])} {iid} ctx {len(ids)} rows {st['n']} "
                f"s2 nrmse(all32) {math.sqrt(float(st['err_sq'].sum() / st['nat_sq'].sum())):.3f} "
                f"({time.time() - t1:.1f}s)")
        out = {"tok": torch.cat(acc["tok"]), "res": torch.cat(acc["res"]),
               **{f"src.{k}": torch.cat(v) for k, v in acc["src"].items()},
               "nat_sum": acc["nat_sum"], "nat_sq": acc["nat_sq"], "err_sq": acc["err_sq"],
               "n_rows": torch.tensor(acc["n"])}
        meta = {"ids": acc["ids"], "slots": [[m.target_layer, m.target_slot] for m in slots],
                "inputs": {f"{m.target_layer}.{m.target_slot}": [[l, s] for l, s in m.inputs] for m in slots}}
        t1 = time.time()
        torch.save({"t": out, "meta": meta}, CAP / f"rank{a.rank}_{split}.pt")
        log(f"rank {a.rank} {split}: saved {out['tok'].shape[0]} rows in {time.time() - t1:.0f}s")
    (ROOT / f"sink_rank{a.rank}.json").write_text(json.dumps(sink, indent=1))
    log(f"rank {a.rank} capture done in {time.time() - t0:.0f}s")
    return 0


def cmd_smoke(a) -> int:  # noqa: ANN001
    """Capture one gate prompt (all rows) and compare per-layer s2 NRMSE (uncentered, centered per prompt) with
    gate_s2.json (which came from the eval build path's _put_native spy)."""
    from kvt.evals.protocol import build_prompt
    from kvt.maps import tokfeat
    from kvt.methods import attn_refine as ar

    dev = "cuda:0"
    ctx, spec, pair, tok, items, keep, gate, head = context()
    h0 = len(head)
    g = json.loads(GATE.read_text())
    row = g["rows"][a.which]
    it = {i.id: i for i in items}[row["id"]]
    p = build_prompt(spec, it, ctx.models[pair.receiver], tok, qonly=False)
    ids = tuple(p.ids[:p.context_len])
    assert len(ids) == row["ctx"] and h0 == row["head"], (len(ids), row["ctx"], h0)
    base, _, _ = base_map()
    slots = sorted((m for m in base.to(dev, torch.bfloat16).layers
                    if m.target_slot in ("k", "v") and m.target_layer % 4 == 3),
                   key=lambda m: (m.target_layer, m.target_slot))
    del base
    src, tgt = load_models(ctx, pair, dev)
    geo = ar.receiver_geometry(tgt)
    emb = tokfeat.table(src).detach().to(dev)
    _, _, res, _, doc = capture_item(src, tgt, ids, slots, emb, geo, h0, None, 0, dev)
    worst = 0.0
    for j, m in enumerate(slots):
        nat = doc.nat[(m.target_layer, m.target_slot)][h0:].float().reshape(-1, 4, 256)
        r = res[:, j].float().reshape(-1, 4, 256)
        mu = nat.mean(0, keepdim=True)
        e = r.pow(2).sum().sqrt()
        mine = (float(e / nat.pow(2).sum().sqrt()), float(e / (nat - mu).pow(2).sum().sqrt()))
        ref = (row["layers"][str(m.target_layer)][m.target_slot], row["layers"][str(m.target_layer)][m.target_slot + "_c"])
        d = max(abs(mine[0] - ref[0]), abs(mine[1] - ref[1]))
        worst = max(worst, d)
        log(f"L{m.target_layer}.{m.target_slot}: capture {mine[0]:.4f}/{mine[1]:.4f} gate {ref[0]:.4f}/{ref[1]:.4f} "
            f"|d| {d:.1e}")
    log(f"SMOKE {'PASS' if worst < 2e-3 else 'FAIL'}: max |d nrmse| {worst:.2e} on {row['id']} ctx {len(ids)}")
    return 0


# ------------------------------------------------------------------------------------------------ train
def load_caps(split: str, group: int, dev: str):  # noqa: ANN201
    parts = [torch.load(CAP / f"rank{r}_{split}.pt", mmap=True) for r in (0, 1)]
    meta = parts[0]["meta"]
    assert parts[1]["meta"]["slots"] == meta["slots"]
    sl = slice(16 * group, 16 * group + 16)
    slots = [tuple(s) for s in meta["slots"][sl]]
    need = sorted({f"{l}.{s}" for key in (f"{L}.{S}" for L, S in slots) for l, s in meta["inputs"][key] if s != "tok"})
    data = {"tok": torch.cat([p["t"]["tok"] for p in parts]).to(dev),
            "res": torch.cat([p["t"]["res"][:, sl] for p in parts]).to(dev)}
    for k in need:
        data[k] = torch.cat([p["t"][f"src.{k}"] for p in parts]).to(dev)
    stats = {f: sum(p["t"][f][sl] for p in parts) for f in ("nat_sum", "nat_sq", "err_sq")}
    n = int(sum(int(p["t"]["n_rows"].sum()) for p in parts))
    ids = [i for p in parts for i in p["meta"]["ids"]]
    inputs = [[(l, s) for l, s in meta["inputs"][f"{L}.{S}"]] for L, S in slots]
    del parts
    return data, stats, n, ids, slots, inputs


def make_x(data: dict, inputs, idx: torch.Tensor) -> torch.Tensor:  # noqa: ANN001
    """[S, B, 7168] bf16 slot inputs of rows ``idx`` in each slot's concat order."""
    xs = []
    for inp in inputs:
        xs.append(torch.cat([data["tok"][idx] if s == "tok" else data[f"{l}.{s}"][idx] for l, s in inp], -1))
    return torch.stack(xs)


def feature_moments(data: dict, inputs, n: int, dev: str):  # noqa: ANN001, ANN201
    """Per-slot mean / std [S, 7168] of x over the train rows (fp64 accumulation, chunked)."""
    keys = {("tok" if s == "tok" else f"{l}.{s}") for inp in inputs for l, s in inp}
    mom = {}
    for k in keys:
        t = data[k]
        s1 = torch.zeros(t.shape[1], dtype=torch.float64, device=dev)
        s2 = torch.zeros_like(s1)
        for i in range(0, n, 65536):
            c = t[i:i + 65536].double()
            s1 += c.sum(0)
            s2 += c.pow(2).sum(0)
        mu = s1 / n
        mom[k] = (mu, (s2 / n - mu * mu).clamp(min=0).sqrt())
    mean = torch.stack([torch.cat([mom["tok" if s == "tok" else f"{l}.{s}"][0] for l, s in inp]) for inp in inputs])
    std = torch.stack([torch.cat([mom["tok" if s == "tok" else f"{l}.{s}"][1] for l, s in inp]) for inp in inputs])
    return mean.float(), std.float().clamp(min=1e-3)


def linear_refit(tr: dict, es: dict, inputs, ntr: int, nes: int, es_den_c, es_den_u, dev: str, log_,  # noqa: ANN001
                 keep_dw: list | None = None):
    """Closed-form ridge toward W0 (dW on the residual) per slot on the same train rows; lam picked on early-stop.
    ``keep_dw``: append each slot's chosen dW (fp32, CPU)."""
    assert not torch.backends.cuda.matmul.allow_tf32
    S = len(inputs)
    out = {"lams": [], "es_nrmse_c": [], "es_nrmse": [], "rel_lam": []}
    rels = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2)
    for j in range(S):
        G = torch.zeros(7168, 7168, dtype=torch.float32, device=dev)
        B = torch.zeros(7168, 1024, dtype=torch.float32, device=dev)
        for i in range(0, ntr, 32768):
            idx = torch.arange(i, min(i + 32768, ntr), device=dev)
            X = make_x(tr, [inputs[j]], idx)[0].float()
            G += X.T @ X
            B += X.T @ tr["res"][idx, j].float()
        Gd = G.double()
        Bd = B.double()
        scale = float(torch.diagonal(Gd).mean())
        eye = torch.eye(7168, dtype=torch.float64, device=dev)
        best = None
        for rel in rels:
            L, info = torch.linalg.cholesky_ex(Gd + rel * scale * eye)
            if int(info) != 0:
                continue
            dW = torch.cholesky_solve(Bd, L).float()
            err = 0.0
            for i in range(0, nes, 32768):
                idx = torch.arange(i, min(i + 32768, nes), device=dev)
                X = make_x(es, [inputs[j]], idx)[0].float()
                err += float((es["res"][idx, j].float() - X @ dW).double().pow(2).sum())
            if best is None or err < best[0]:
                best = (err, rel, dW.cpu() if keep_dw is not None else None)
        out["rel_lam"].append(best[1])
        if keep_dw is not None:
            keep_dw.append(best[2])
        out["es_nrmse_c"].append(math.sqrt(best[0] / float(es_den_c[j])))
        out["es_nrmse"].append(math.sqrt(best[0] / float(es_den_u[j])))
        del G, B, Gd, Bd, eye
        log_(f"linear refit slot {j}: rel lam {best[1]:.0e} es nrmse {out['es_nrmse'][-1]:.4f} "
             f"centered {out['es_nrmse_c'][-1]:.4f}")
    return out


def cmd_train(a) -> int:  # noqa: ANN001
    dev = "cuda:0"
    torch.manual_seed(1000 + a.group)
    t0 = time.time()
    tr, trs, ntr, trids, slots, inputs = load_caps("train", a.group, dev)
    es, ess, nes, esids, _, _ = load_caps("es", a.group, dev)
    S, H, D_IN, D_OUT = len(slots), a.hidden, 7168, 1024
    log(f"group {a.group}: slots {slots[0]}..{slots[-1]}; train {ntr} rows ({len(trids)} items), es {nes} rows "
        f"({len(esids)} items); loaded in {time.time() - t0:.0f}s; GPU {torch.cuda.memory_allocated() / 2**30:.1f} GiB")
    assert tr["tok"].shape[0] == ntr and es["tok"].shape[0] == nes
    # denominators: centered native variance per row (train mu), uncentered
    def dens(st, n):  # noqa: ANN001, ANN202
        mu = st["nat_sum"] / n
        return (st["nat_sq"] - n * mu.pow(2).sum(-1)), st["nat_sq"]

    tr_c, tr_u = dens(trs, ntr)
    es_c, es_u = dens(ess, nes)
    var_row = (tr_c / ntr).float().to(dev)                     # [S] per-row centered variance
    s2_es = {"nrmse": (ess["err_sq"] / es_u).sqrt().tolist(), "nrmse_c": (ess["err_sq"] / es_c).sqrt().tolist()}
    s2_tr = {"nrmse": (trs["err_sq"] / tr_u).sqrt().tolist(), "nrmse_c": (trs["err_sq"] / tr_c).sqrt().tolist()}
    log("s2 es nrmse (u/c): " + " ".join(f"L{l}{s} {u:.3f}/{c:.3f}" for (l, s), u, c in
                                         zip(slots, s2_es["nrmse"], s2_es["nrmse_c"])))
    rec: dict = {"group": a.group, "slots": slots, "n_train_rows": ntr, "n_es_rows": nes, "train_ids": trids,
                 "es_ids": esids, "s2_es": s2_es, "s2_train": s2_tr, "hidden": H, "depth": 2}
    mean, std = feature_moments(tr, inputs, ntr, dev)
    up = (torch.randn(S, D_IN, H, device=dev) / math.sqrt(D_IN)).requires_grad_()
    b1 = torch.zeros(S, 1, H, device=dev, requires_grad=True)
    mid = (torch.randn(S, H, H, device=dev) / math.sqrt(H)).requires_grad_()
    b2 = torch.zeros(S, 1, H, device=dev, requires_grad=True)
    down = torch.zeros(S, H, D_OUT, device=dev, requires_grad=True)
    params = [up, b1, mid, b2, down]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0, betas=(0.9, 0.999))
    best = [p.detach().clone() for p in params]
    best_es = torch.tensor(s2_es["nrmse_c"], device=dev).pow(2)   # step 0 = s2
    best_step = [0] * S
    since = torch.zeros(S, dtype=torch.long)
    curve = []
    bs = a.batch
    steps_per_epoch = ntr // bs
    max_steps = a.epochs * steps_per_epoch
    mean_d, std_d = mean[:, None, :], std[:, None, :]

    def fwd(X):  # noqa: ANN001, ANN202
        Xs = ((X.float() - mean_d) / std_d).to(torch.bfloat16)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            h = F.gelu(torch.baddbmm(b1, Xs, up))
            h = F.gelu(torch.baddbmm(b2, h, mid))
            return torch.bmm(h, down).float()

    def es_eval() -> torch.Tensor:
        err = torch.zeros(S, dtype=torch.float64, device=dev)
        with torch.no_grad():
            for i in range(0, nes, 8192):
                idx = torch.arange(i, min(i + 8192, nes), device=dev)
                out = fwd(make_x(es, inputs, idx))
                err += (out - es["res"][idx].transpose(0, 1).float()).double().pow(2).sum((1, 2))
        return err

    t_train = time.time()
    step, run_loss = 0, 0.0
    g = torch.Generator(device=dev).manual_seed(1)
    stop = False
    for ep in range(a.epochs):
        perm = torch.randperm(ntr, device=dev, generator=g)
        for k in range(steps_per_epoch):
            idx = perm[k * bs:(k + 1) * bs]
            X = make_x(tr, inputs, idx)
            R = tr["res"][idx].transpose(0, 1).float()                         # [S, B, 1024]
            out = fwd(X)
            loss_s = (out - R).pow(2).sum((1, 2)) / (bs * var_row)
            loss = loss_s.mean()
            lr = a.lr * min(1.0, (step + 1) / a.warmup)
            for pg in opt.param_groups:
                pg["lr"] = lr
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            step += 1
            run_loss = 0.98 * run_loss + 0.02 * float(loss) if step > 1 else float(loss)
            if step % a.eval_every == 0 or step == max_steps:
                err = es_eval()
                nc = (err / es_c.to(dev)).sqrt()
                nu = (err / es_u.to(dev)).sqrt()
                cur = (err / es_c.to(dev)).float()
                imp = cur < best_es
                for j in range(S):
                    if bool(imp[j]):
                        for p, bp in zip(params, best):
                            bp[j].copy_(p.detach()[j])
                        best_es[j] = cur[j]
                        best_step[j] = step
                        since[j] = 0
                    else:
                        since[j] += 1
                band = {b: float(nc[[j for j, (l, _) in enumerate(slots) if l in r]].mean())
                        for b, r in LAYER_BANDS.items() if any(l in r for l, _ in slots)}
                bandk = {b: (float(nu[[j for j, (l, s) in enumerate(slots) if l in r and s == "k"]].mean()),
                             float(nc[[j for j, (l, s) in enumerate(slots) if l in r and s == "k"]].mean()),
                             float(nu[[j for j, (l, s) in enumerate(slots) if l in r and s == "v"]].mean()),
                             float(nc[[j for j, (l, s) in enumerate(slots) if l in r and s == "v"]].mean()))
                         for b, r in LAYER_BANDS.items() if any(l in r for l, _ in slots)}
                pt = {"step": step, "epoch": ep, "secs": round(time.time() - t_train, 1), "train_loss": run_loss,
                      "es_nrmse": nu.tolist(), "es_nrmse_c": nc.tolist(), "band_kv_u_c": bandk}
                curve.append(pt)
                log(f"step {step} ep {ep} train {run_loss:.4f} (sqrt {math.sqrt(run_loss):.3f}) es mean c "
                    f"{float(nc.mean()):.4f} improved {int(imp.sum())}/{S} " + " ".join(
                        f"{b}: k {v[0]:.3f}/{v[1]:.3f} v {v[2]:.3f}/{v[3]:.3f}" for b, v in bandk.items())
                    + f" ({time.time() - t_train:.0f}s)")
                if bool((since >= a.patience).all()) or time.time() - t_train > a.max_minutes * 60:
                    stop = True
                    break
        if stop:
            break
    rec.update({"steps": step, "train_seconds": round(time.time() - t_train, 1), "best_step": best_step,
                "best_es_nrmse_c": best_es.sqrt().tolist(), "curve": curve,
                "opt": {"lr": a.lr, "wd": 0.0, "warmup": a.warmup, "batch": bs, "epochs_max": a.epochs,
                        "eval_every": a.eval_every, "patience": a.patience, "max_minutes": a.max_minutes,
                        "autocast": "bf16, fp32 master"}})
    # fold standardization into up / b1: act(((x - m) / s) @ U + b1) = act(x @ (U / s) + (b1 - (m / s) @ U))
    U, B1, M, B2, Dn = (t.detach() for t in best)
    up_f = U / std[:, :, None]
    b1_f = B1[:, 0] - torch.einsum("sf,sfh->sh", mean / std, U)
    torch.save({"slots": slots, "up": up_f.cpu(), "b1": b1_f.cpu(), "mid": M.cpu(), "b2": B2[:, 0].cpu(),
                "down": Dn.cpu()}, ROOT / f"mlp_g{a.group}{a.tag}.pt")
    # check the fold on a few es rows
    with torch.no_grad():
        idx = torch.arange(0, min(2048, nes), device=dev)
        X = make_x(es, inputs, idx).float()
        Xs = (X - mean_d) / std_d
        a1 = F.gelu(torch.baddbmm(B1, Xs, U))
        y1 = torch.bmm(F.gelu(torch.baddbmm(B2, a1, M)), Dn)
        a2 = F.gelu(torch.baddbmm(b1_f[:, None], X, up_f))
        y2 = torch.bmm(F.gelu(torch.baddbmm(B2, a2, M)), Dn)
        rec["fold_rel_err"] = float((y1 - y2).norm() / y1.norm().clamp(min=1e-30))
    (ROOT / f"train_g{a.group}{a.tag}.json").write_text(json.dumps(rec, indent=1, default=str))
    del up, b1, mid, b2, down, best, opt, params, U, B1, M, B2, Dn
    torch.cuda.empty_cache()
    if not a.no_linear:
        t1 = time.time()
        try:
            dws: list | None = [] if a.save_linear else None
            rec["linear"] = linear_refit(tr, es, inputs, ntr, nes, es_c, es_u, dev, log, dws)
            rec["linear"]["seconds"] = round(time.time() - t1, 1)
            if dws is not None:
                torch.save({"slots": slots, "dW": torch.stack(dws), "rel_lam": rec["linear"]["rel_lam"]},
                           ROOT / f"lin_g{a.group}{a.tag}.pt")
        except Exception as e:  # noqa: BLE001 - side column only
            rec["linear"] = {"error": repr(e)}
            log(f"linear refit failed: {e!r}")
        (ROOT / f"train_g{a.group}{a.tag}.json").write_text(json.dumps(rec, indent=1, default=str))
    log(f"group {a.group} done: {step} steps, best es centered nrmse mean {float(best_es.sqrt().mean()):.4f}, "
        f"fold rel err {rec['fold_rel_err']:.1e}; {time.time() - t0:.0f}s total")
    return 0


# ------------------------------------------------------------------------------------------------ write
def cmd_write(a) -> int:  # noqa: ANN001
    from kvt import paths
    from kvt.config.keys import plain
    from kvt.fit import config_context, fit_inputs
    from kvt.maps.artifact import MlpResidual
    from kvt.store import atomic

    ctx = config_context((PAIR,), (BASE, NEW))
    rmc = fit_inputs(ctx, PAIR, NEW).method.stage2.recon_mlp
    assert rmc is not None and rmc.docs == DOCS and (rmc.hidden == 0) == a.linear, (rmc, DOCS, a.linear)
    pair = ctx.pairs[PAIR]
    fb, fn = fit_inputs(ctx, PAIR, BASE), fit_inputs(ctx, PAIR, NEW)
    rkey = fn.run_key
    assert fb.run_key == "bde6c40991a72115" and rkey != fb.run_key
    base, _, bdig = base_map()
    w = {}
    recs = []
    for g in (0, 1):
        d = torch.load(ROOT / f"{'lin' if a.linear else 'mlp'}_g{g}{a.tag}.pt")
        for j, (l, s) in enumerate(d["slots"]):
            w[(int(l), str(s))] = ({"dW": d["dW"][j]} if a.linear else
                                   {k: d[k][j] for k in ("up", "b1", "mid", "b2", "down")})
        recs.append(json.loads((ROOT / f"train_g{g}{a.tag}.json").read_text()))
    assert len(w) == 32

    def r16(t: torch.Tensor) -> torch.Tensor:
        return t.to(torch.bfloat16).to(torch.float32).contiguous()

    layers, macs_mlp, params_mlp = [], 0, 0
    for m in base.layers:
        key = (m.target_layer, m.target_slot)
        if key in w and a.linear:   # W = W0 + dW (closed-form ridge refit toward W0), no MLP
            layers.append(replace(m, W=(m.W.float() + w[key]["dW"].float()).contiguous()))
        elif key in w:
            t = w[key]
            mlp = MlpResidual(up=r16(t["up"]), b1=r16(t["b1"]), down=r16(t["down"]), activation="gelu_erf",
                              mid=r16(t["mid"]), b2=r16(t["b2"]))
            layers.append(replace(m, mlp=mlp))
            params_mlp += sum(int(x.numel()) for x in (mlp.up, mlp.b1, mlp.mid, mlp.b2, mlp.down))
            macs_mlp += int(mlp.up.numel() + mlp.mid.numel() + mlp.down.numel())
        else:
            layers.append(m)
    new = replace(base, layers=tuple(layers))
    for m0, m1 in zip(base.layers, new.layers):
        if (m0.target_layer, m0.target_slot) not in w:
            assert m1 is m0 and m1.mlp is None
        elif a.linear:
            assert m1.mlp is None and m1.x_mean is None and m1.y_mean is None and not torch.equal(m1.W, m0.W)
        else:
            assert torch.equal(m1.W, m0.W) and m1.x_mean is None and m1.y_mean is None
    macs_map = sum(int(m.W.numel()) for m in base.layers)
    method = plain(fn.method)
    new = new.with_meta(run_key=rkey, map_name=NEW, method=method)
    digest = new.digest()
    s2rec = json.loads(paths.hot(paths.map_record_rel(PAIR, fb.run_key)).read_text())
    commit = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    items = json.loads((ROOT / "items.json").read_text())
    record = dict(s2rec)
    record.update({
        "run_key": rkey, "map_name": NEW, "override": plain(pair.maps[NEW].override), "method": method,
        "digest": digest,
        "recon_mlp": {
            "base": {"map": BASE, "run_key": fb.run_key, "digest": bdig,
                     "note": "W0 = s2's W on the 32 attention slots (frozen); every other slot bit-identical"},
            "slots": [[l, s] for l, s in sorted(w)], "hidden": 0 if a.linear else recs[0]["hidden"],
            "depth": 0 if a.linear else 2, "kind": "linear ridge refit W0 + dW" if a.linear else "mlp",
            "activation": "gelu_erf", "params": params_mlp, "macs_per_token_mlp": macs_mlp,
            "macs_per_token_base_map": macs_map,
            "train_items": [i["id"] for i in items["items"] if i["split"] == "train"],
            "es_items": [i["id"] for i in items["items"] if i["split"] == "es"],
            "head_rows_excluded": items["h0"], "row_frac": ROW_FRAC, "es_row_frac": ES_ROW_FRAC or 1.0,
            "chunk": CHUNK, "docs": items.get("docs", "gsminf@on eval-split prompts (no screen / gate item)"),
            "groups": [{k: v for k, v in r.items() if k not in ("train_ids", "es_ids")} for r in recs]},
        "provenance": {**s2rec.get("provenance", {}), "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "script": "scripts/fixq_recon_mlp.py", "commit": commit}})
    out_rec = paths.hot(paths.map_record_rel(PAIR, rkey))
    t0 = time.time()
    new.save(paths.hot(paths.map_file_rel(PAIR, rkey)))
    from kvt.maps.artifact import SlotMap

    back = SlotMap.load(paths.hot(paths.map_file_rel(PAIR, rkey)))
    assert back.digest() == digest
    same = 0
    for m0, m1 in zip(base.layers, back.layers):
        assert (m0.target_layer, m0.target_slot) == (m1.target_layer, m1.target_slot)
        if (m0.target_layer, m0.target_slot) in w and a.linear:
            assert m1.mlp is None and torch.equal(m1.W, (m0.W.float() + w[(m0.target_layer, m0.target_slot)]["dW"]))
        elif (m0.target_layer, m0.target_slot) in w:
            assert torch.equal(m0.W, m1.W) and m1.mlp is not None and m1.mlp.depth == 2
        else:
            assert m1.mlp is None and set(m0.tensors()) == set(m1.tensors())
            assert all(torch.equal(m0.tensors()[k], m1.tensors()[k]) for k in m0.tensors())
            same += 1
    record["recon_mlp"]["identical_other_slots"] = same
    log(f"reloaded: digest ok; {same} other slot maps bit-identical to s2; 32 attention slots "
        f"{'W0 + dW' if a.linear else 'W0 identical + MLP'}")
    atomic.write_json_atomic(out_rec, record)
    log(f"wrote {NEW} run key {rkey} digest {digest} in {time.time() - t0:.0f}s; MLP params {params_mlp / 1e9:.2f} B, "
        f"MACs/token MLP {macs_mlp / 1e9:.2f} G vs base map {macs_map / 1e9:.2f} G")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--docs", choices=("bench", "stage1"), default="bench")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture")
    c.add_argument("--rank", type=int, required=True)
    c.add_argument("--world", type=int, default=2)
    s = sub.add_parser("smoke")
    s.add_argument("--which", type=int, default=0)
    t = sub.add_parser("train")
    t.add_argument("--group", type=int, required=True)
    t.add_argument("--hidden", type=int, default=4096)
    t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--batch", type=int, default=4096)
    t.add_argument("--warmup", type=int, default=100)
    t.add_argument("--epochs", type=int, default=8)
    t.add_argument("--eval-every", type=int, default=250)
    t.add_argument("--patience", type=int, default=3)
    t.add_argument("--max-minutes", type=float, default=45)
    t.add_argument("--no-linear", action="store_true")
    t.add_argument("--save-linear", action="store_true", help="save the ridge dW per slot (lin_g<g>.pt)")
    t.add_argument("--tag", default="", help="suffix of the saved weights / record (kept side by side)")
    w = sub.add_parser("write")
    w.add_argument("--tag", default="", help="which trained run to write")
    w.add_argument("--linear", action="store_true", help="write the ridge refit (lin_g<g>.pt) as the linear map")
    a = ap.parse_args()
    if a.docs == "stage1":
        global ROOT, CAP, NEW, ES_ROW_FRAC, DOCS
        DOCS, NEW, ES_ROW_FRAC = "stage1", NEW_G, ROW_FRAC
        ROOT = Path("/root/kvt/fixq/r5g/rmlp")
        CAP = ROOT / "cap"
    if getattr(a, "linear", False):
        assert DOCS == "stage1"
        NEW = NEW_LIN_G
    log(f"docs {DOCS}: root {ROOT}, map {NEW}, train row frac {ROW_FRAC}, es row frac {ES_ROW_FRAC}")
    return {"capture": cmd_capture, "smoke": cmd_smoke, "train": cmd_train, "write": cmd_write}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
