"""fixq R8: rmlp16g with per-(layer, slot) gains to the NATIVE RMS on k and v of the 16 attention layers (no constant).

g_ls = RMS(native slot rows) / RMS(rmlp16g slot output), pooled over heads and rows of the 32 GENERIC select docs of
the canonical stage-1 DocSet (sink row dropped, all other rows). Folded map-side: W *= g, MLP down *= g, so the slot
output is exactly g * rmlp16g's (receiver unchanged). s2's own ratio RMS(native) / RMS(s2) is a diagnostic only.

Subcommands (pod, one GPU each via CUDA_VISIBLE_DEVICES):
  stats --rank r --world 2 [--maps s2,rmlp16g] [--max-docs n] [--tag t]   per-rank fp64 sums of y^2, y, native
  gains                                                                   combine ranks -> gains.json
  write                                                                   fold -> sup1k_s2_tok_rmlp16g_n + record
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import fixq_recon_mlp as R  # noqa: E402

PAIR = R.PAIR
OVL, NEW = "sup1k_s2_tok_rmlp16g", "sup1k_s2_tok_rmlp16g_n"
KEYS = {"s2": "bde6c40991a72115", "rmlp16g": "94d79659e7b4bb9b"}
OUT = Path("/root/kvt/fixq/r8")
CLIP = (0.25, 4.0)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def map_path(rk: str) -> Path:
    from kvt import paths

    return paths.hot(paths.map_file_rel(PAIR, rk))


def attn_maps(rk: str, dev: str) -> dict:
    """The 32 attention slot maps of run key ``rk``, bf16 on ``dev`` (the eval apply dtype)."""
    from kvt.maps.artifact import SlotMap

    m = SlotMap.load(map_path(rk))
    out = {}
    for x in m.layers:
        if x.target_slot in ("k", "v") and x.target_layer % 4 == 3:
            mv = lambda t: None if t is None else t.to(dev, torch.bfloat16)  # noqa: E731
            mlp = None if x.mlp is None else replace(x.mlp, up=mv(x.mlp.up), b1=mv(x.mlp.b1), down=mv(x.mlp.down),
                                                     mid=mv(x.mlp.mid), b2=mv(x.mlp.b2))
            out[(x.target_layer, x.target_slot)] = replace(x, W=mv(x.W), x_mean=mv(x.x_mean), y_mean=mv(x.y_mean),
                                                           mlp=mlp)
    del m
    assert len(out) == 32, len(out)
    return out


def run_key(name: str) -> str:
    from kvt.fit import config_context, fit_inputs

    return fit_inputs(config_context((PAIR,), (name,)), PAIR, name).run_key


def cmd_stats(a) -> int:  # noqa: ANN001
    from kvt.maps import tokfeat
    from kvt.methods import attn_refine as ar

    dev = "cuda:0"
    torch.backends.cuda.matmul.allow_tf32 = False
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    ctx, pair, h0, sel, sha = R.stage1_select()
    es = [x for x in sel if x[0] == "es"]
    assert len(es) == 32, len(es)
    mine = es[a.rank::a.world][: a.max_docs or None]
    names = a.maps.split(",")
    keys = {**KEYS, "new": run_key(NEW)}
    maps = {n: attn_maps(keys[n], dev) for n in names}
    slots = sorted(maps[names[0]])
    for n in names:
        for k in slots:
            assert list(maps[n][k].inputs) == list(maps[names[0]][k].inputs), (n, k)
    log(f"rank {a.rank}: {len(mine)} select docs (DocSet {sha}, h0 {h0}); maps {names} in {time.time() - t0:.0f}s")
    src, tgt = R.load_models(ctx, pair, dev)
    assert [l for l, s in slots[::2]] == list(tgt.attn_layers)
    geo = ar.receiver_geometry(tgt)
    emb = tokfeat.table(src).detach().to(dev)
    src_inputs = sorted({i for m in maps[names[0]].values() for i in m.inputs})
    z = lambda: torch.zeros(1024, dtype=torch.float64, device=dev)  # noqa: E731
    acc = {(k, n): {"sq": 0.0, "sum": z(), "err": 0.0} for k in slots for n in ("nat", *names)}
    nrows = 0
    with torch.no_grad():
        for d, (_, _, iid, ids) in enumerate(mine):
            t1 = time.time()
            T = len(ids)
            doc, _ = ar.capture_doc(src, tgt, ids, src_inputs=src_inputs, layers=sorted({l for l, _ in slots}),
                                    qpos=torch.tensor([T - 1]), chunk=R.CHUNK, geo=geo, keep_native=True, store=dev)
            tokb = ar.token_block(doc, emb, torch.device(dev))
            nrows += T - h0
            for k in slots:
                X = ar.doc_features(doc, maps[names[0]][k], tokb, torch.device(dev))[h0:]
                nat = doc.nat[k][h0:].double()
                acc[(k, "nat")]["sq"] += float(nat.pow(2).sum())
                acc[(k, "nat")]["sum"] += nat.sum(0)
                for n in names:
                    y = maps[n][k].apply(X[None], dtype=torch.bfloat16)[0].double()
                    e = acc[(k, n)]
                    e["sq"] += float(y.pow(2).sum())
                    e["sum"] += y.sum(0)
                    e["err"] += float((y - nat).pow(2).sum())
                del X, nat
            del doc, tokb
            torch.cuda.empty_cache()
            log(f"rank {a.rank} doc {d + 1}/{len(mine)} {iid} ctx {T} ({time.time() - t1:.1f}s)")
    rec = {"rank": a.rank, "world": a.world, "docs": [x[2] for x in mine], "docs_sha": sha, "h0": h0, "rows": nrows,
           "maps": {n: keys[n] for n in names},
           "acc": {f"{l}.{s}.{n}": {"sq": v["sq"], "sum": v["sum"].cpu().tolist(), "err": v["err"]}
                   for ((l, s), n), v in acc.items()}}
    (OUT / f"stats{a.tag}_rank{a.rank}.json").write_text(json.dumps(rec))
    log(f"rank {a.rank} done in {time.time() - t0:.0f}s, {nrows} rows")
    return 0


def summarize(tag: str, world: int = 2) -> dict:
    """Per (layer, slot): RMS of native / each map, centered RMS (about the per-channel row mean), NRMSE."""
    parts = [json.loads((OUT / f"stats{tag}_rank{r}.json").read_text()) for r in range(world)]
    n = sum(p["rows"] for p in parts) * 1024
    names = list(parts[0]["maps"])
    out: dict = {"docs": [d for p in parts for d in p["docs"]], "docs_sha": parts[0]["docs_sha"],
                 "rows": n // 1024, "maps": parts[0]["maps"], "slots": {}}
    keys = sorted({tuple(k.split(".")[:2]) for k in parts[0]["acc"]}, key=lambda t: (int(t[0]), t[1]))
    for l, s in keys:
        st = {}
        for nm in ("nat", *names):
            sq = sum(p["acc"][f"{l}.{s}.{nm}"]["sq"] for p in parts)
            mu = torch.tensor([p["acc"][f"{l}.{s}.{nm}"]["sum"] for p in parts], dtype=torch.float64).sum(0) / (n / 1024)
            st[nm] = {"rms": math.sqrt(sq / n), "crms": math.sqrt(max(sq / n - float(mu.pow(2).mean()), 0.0)),
                      "mean_rms": float(mu.pow(2).mean().sqrt())}
            if nm != "nat":
                st[nm]["nrmse"] = math.sqrt(sum(p["acc"][f"{l}.{s}.{nm}"]["err"] for p in parts) / sq_nat)
            else:
                sq_nat = sq
        for nm in names:
            st[nm]["gain_plain"] = st["nat"]["rms"] / st[nm]["rms"]
            st[nm]["gain_centered"] = st["nat"]["crms"] / st[nm]["crms"]
        out["slots"][f"{l}.{s}"] = st
    return out


def cmd_gains(a) -> int:  # noqa: ANN001
    s = summarize(a.tag)
    assert len(s["docs"]) == 32 and len(set(s["docs"])) == 32
    s["target"] = "native"
    s["rule"] = "g = RMS(native) / RMS(rmlp16g) per (layer, slot), pooled over heads and rows; no constant"
    s["gains"] = {k: v["rmlp16g"]["gain_plain"] for k, v in s["slots"].items()}
    s["gains_s2_diag"] = {k: v["s2"]["gain_plain"] for k, v in s["slots"].items()}
    (OUT / "gains.json").write_text(json.dumps(s, indent=1))
    print("| layer | g_k rmlp16g | g_v rmlp16g | g_k s2 (diag) | g_v s2 (diag) | gc_k rmlp16g | gc_v rmlp16g |")
    print("|---|---|---|---|---|---|---|")
    for l in range(3, 64, 4):
        e = lambda sl, m, f: s["slots"][f"{l}.{sl}"][m][f]  # noqa: E731
        print(f"| {l} | {e('k', 'rmlp16g', 'gain_plain'):.3f} | {e('v', 'rmlp16g', 'gain_plain'):.3f} | "
              f"{e('k', 's2', 'gain_plain'):.3f} | {e('v', 's2', 'gain_plain'):.3f} | "
              f"{e('k', 'rmlp16g', 'gain_centered'):.3f} | {e('v', 'rmlp16g', 'gain_centered'):.3f} |")
    return 0


def cmd_write(a) -> int:  # noqa: ANN001
    from kvt import paths
    from kvt.config.keys import plain
    from kvt.fit import config_context, fit_inputs
    from kvt.maps.artifact import SlotMap
    from kvt.store import atomic

    ctx = config_context((PAIR,), (OVL, NEW))
    pair = ctx.pairs[PAIR]
    fo, fn = fit_inputs(ctx, PAIR, OVL), fit_inputs(ctx, PAIR, NEW)
    sg = fn.method.stage2.slot_gain
    assert sg is not None and (sg.slot, sg.rule, sg.docs, tuple(sg.clip)) == ("kv", "rms_native", "stage1_select", CLIP)
    assert fn.method.stage2.recon_mlp == fo.method.stage2.recon_mlp and fo.run_key == KEYS["rmlp16g"]
    rkey = fn.run_key
    assert rkey not in KEYS.values()
    G = json.loads((OUT / "gains.json").read_text())
    assert G["maps"]["rmlp16g"] == KEYS["rmlp16g"] and len(G["docs"]) == 32
    g = {(int(k.split(".")[0]), k.split(".")[1]): v for k, v in G["gains"].items()}
    assert len(g) == 32
    clipped = [k for k, v in g.items() if not CLIP[0] <= v <= CLIP[1]]
    assert not clipped, clipped
    orec = json.loads(paths.hot(paths.map_record_rel(PAIR, fo.run_key)).read_text())
    t0 = time.time()
    base = SlotMap.load(map_path(fo.run_key))
    assert base.digest() == orec["digest"], (base.digest(), orec["digest"])
    log(f"loaded rmlp16g {fo.run_key} in {time.time() - t0:.0f}s")

    def fold(m, gain: float):  # noqa: ANN001, ANN202
        assert m.x_mean is None and m.mlp is not None
        gg = torch.tensor(gain, dtype=torch.float32)
        return replace(m, W=(m.W.float() * gg).contiguous(),
                       y_mean=None if m.y_mean is None else (m.y_mean.float() * gg).contiguous(),
                       mlp=replace(m.mlp, down=(m.mlp.down.float() * gg).contiguous()))

    layers = [fold(m, g[(m.target_layer, m.target_slot)]) if (m.target_layer, m.target_slot) in g else m
              for m in base.layers]
    new = replace(base, layers=tuple(layers))
    method = plain(fn.method)
    new = new.with_meta(run_key=rkey, map_name=NEW, method=method)
    digest = new.digest()
    new.save(map_path(rkey))
    back = SlotMap.load(map_path(rkey))
    assert back.digest() == digest
    same = changed = 0
    for m0, m1 in zip(base.layers, back.layers):
        key = (m0.target_layer, m0.target_slot)
        assert key == (m1.target_layer, m1.target_slot)
        t0_, t1_ = m0.tensors(), m1.tensors()
        assert set(t0_) == set(t1_), key
        if key in g:
            ref = fold(m0, g[key]).tensors()
            assert all(torch.equal(t1_[k], ref[k].to(t1_[k].dtype)) for k in t1_), key
            assert all(torch.equal(t1_[k], t0_[k]) for k in t1_ if k not in ("W", "mlp.down", "y_mean")), key
            changed += 1
        else:
            assert all(torch.equal(t0_[k], t1_[k]) for k in t0_), key
            same += 1
    assert changed == 32
    # fp32 apply on random rows: new == g * rmlp16g
    gen = torch.Generator().manual_seed(0)
    worst = 0.0
    for m0, m1 in zip(base.layers, back.layers):
        key = (m0.target_layer, m0.target_slot)
        if key in g:
            x = torch.randn(1, 64, m0.d_in, generator=gen)
            r = g[key] * m0.apply(x, dtype=torch.float32)
            worst = max(worst, float((m1.apply(x, dtype=torch.float32) - r).abs().max() / r.abs().max()))
    commit = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    record = dict(orec)
    record.update({
        "run_key": rkey, "map_name": NEW, "override": plain(pair.maps[NEW].override), "method": method,
        "digest": digest,
        "slot_gain": {
            "base": {"map": OVL, "run_key": fo.run_key, "digest": orec["digest"]},
            "rule": "rms_native: y' = g y per (layer, slot), g = RMS(native) / RMS(rmlp16g y) pooled over heads and "
                    "rows; folded into W and MLP down",
            "clip": list(CLIP), "clipped": 0, "slots": [[l, s] for l, s in sorted(g)],
            "docs": f"GENERIC generic-mix-v4-qwen3.8 stage-1 DocSet {G['docs_sha']}: the 32 select docs, all rows "
                    "but the sink row",
            "select_docs": G["docs"], "rows": G["rows"],
            "gains": {f"{l}.{s}": g[(l, s)] for l, s in sorted(g)},
            "gains_s2_diag": G["gains_s2_diag"],
            "check_fp32_rel_err": worst, "identical_other_slots": same, "inference_macs_added": 0},
        "provenance": {**orec.get("provenance", {}), "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "script": "scripts/fixq_rmlp_gains.py", "commit": commit}})
    atomic.write_json_atomic(paths.hot(paths.map_record_rel(PAIR, rkey)), record)
    log(f"wrote {NEW} run key {rkey} digest {digest} in {time.time() - t0:.0f}s; {same} other slot maps "
        f"bit-identical to rmlp16g, {changed} gained; fp32 apply vs g * rmlp16g max rel {worst:.2e}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stats")
    s.add_argument("--rank", type=int, required=True)
    s.add_argument("--world", type=int, default=2)
    s.add_argument("--maps", default="s2,rmlp16g")
    s.add_argument("--max-docs", type=int, default=0)
    s.add_argument("--tag", default="")
    gs = sub.add_parser("gains")
    gs.add_argument("--tag", default="")
    sub.add_parser("write")
    a = ap.parse_args()
    return {"stats": cmd_stats, "gains": cmd_gains, "write": cmd_write}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
