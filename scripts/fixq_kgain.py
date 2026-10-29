"""fixq R6: a generic-calibrated CENTERED per-head key de-shrink on the canonical s2 map (no retraining).

On the k slot of the 16 Qwen3.8-27B full-attention layers (3, 7, ..., 63), per (layer l, kv head h):
    y' = m_hat + gamma_lh * (y_hat - m_hat),  gamma_lh = sqrt(E|k_nat - mu_nat|^2 / E|y_hat - m_hat|^2) clipped [1, 4]
y_hat = s2's mapped k (fp32 apply), m_hat its per-head mean, mu_nat the native per-head mean. gamma, m_hat, mu_nat come
ONLY from the GENERIC canonical stage-1 DocSet rows captured in R5g (/root/kvt/fixq/r5g/rmlp/cap/rank{0,1}_train.pt:
200 train docs, seeded quarter of rows, sink row dropped); the 32 select docs (rank{0,1}_es.pt) are used for the report.
No eval-benchmark data enters any parameter. The gain is folded into the map: W[:, head h] *= gamma,
y_mean[head h] = gamma * y_mean_old + (1 - gamma) * m_hat_h; V, every DeltaNet slot and the other slot maps stay
bit-identical to s2.

Subcommands (pod, one GPU each via CUDA_VISIBLE_DEVICES):
  stats --group g   g 0: layers 3-31, g 1: 35-63. Train pass (s2 k: gamma, m_hat, mu_nat; variance-formula gains),
                    then the select-doc spread diagnostic for s2 / s1 / rlin16g / rmlp16g (k AND v) and kcg (k).
  write             fold the gains into s2 -> sup1k_s2_tok_kcg16, record, assert other slot maps bit-identical,
                    check the written map reproduces m_hat + gamma (y_hat - m_hat) on select rows.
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

R.ROOT = Path("/root/kvt/fixq/r5g/rmlp")
R.CAP = R.ROOT / "cap"
PAIR = R.PAIR
BASE, NEW = "sup1k_s2_tok", "sup1k_s2_tok_kcg16"
OUT = Path("/root/kvt/fixq/r6")
S1_PATH = Path("/root/kvt/resume/103226cd7af34696/681257359318561b/stage1_map.safetensors")
OTHER = {"rlin16g": "fa881dc32640683e", "rmlp16g": "94d79659e7b4bb9b"}
CLIP = (1.0, 4.0)
H, HD = 4, 256
CH = 32768


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


class Acc:
    """Per-head fp64 sums of mapped y vs native n over rows."""

    def __init__(self, dev: str) -> None:
        z = lambda *s: torch.zeros(*s, dtype=torch.float64, device=dev)  # noqa: E731
        self.n = 0
        self.sy, self.sn = z(H, HD), z(H, HD)
        self.yy, self.nn, self.yn, self.ee = z(H), z(H), z(H), z(H)

    def add(self, y: torch.Tensor, n: torch.Tensor) -> None:
        y = y.double().reshape(-1, H, HD)
        n = n.double().reshape(-1, H, HD)
        self.n += y.shape[0]
        self.sy += y.sum(0)
        self.sn += n.sum(0)
        self.yy += y.pow(2).sum((0, 2))
        self.nn += n.pow(2).sum((0, 2))
        self.yn += (y * n).sum((0, 2))
        self.ee += (y - n).pow(2).sum((0, 2))

    def summary(self) -> dict:
        n = self.n
        m, mu = self.sy / n, self.sn / n
        cyy = self.yy - n * m.pow(2).sum(-1)
        cnn = self.nn - n * mu.pow(2).sum(-1)
        cyn = self.yn - n * (m * mu).sum(-1)
        f = lambda t: [float(x) for x in t]  # noqa: E731
        return {"n": n,
                "rms_ratio": f((self.yy / self.nn).sqrt()), "rms_ratio_c": f((cyy / cnn).sqrt()),
                "cos": f(self.yn / (self.yy * self.nn).sqrt()), "cos_c": f(cyn / (cyy * cnn).sqrt()),
                "nrmse": f((self.ee / self.nn).sqrt()), "nrmse_c": f((self.ee / cnn).sqrt()),
                "gain_var": f((self.nn / (self.nn - self.ee).clamp_min(1e-30)).sqrt()),
                "gain_var_c": f((cnn / (cnn - self.ee).clamp_min(1e-30)).sqrt()),
                "gamma_raw": f((cnn / cyy).sqrt()),
                "agg": {"yy": float(self.yy.sum()), "nn": float(self.nn.sum()), "cyy": float(cyy.sum()),
                        "cnn": float(cnn.sum()), "ee": float(self.ee.sum())}}


def on(m, dev: str):  # noqa: ANN001, ANN201
    """One slot map with every tensor on ``dev`` in fp32."""
    mv = lambda t: None if t is None else t.to(dev, torch.float32)  # noqa: E731
    mlp = None if m.mlp is None else replace(m.mlp, up=mv(m.mlp.up), b1=mv(m.mlp.b1), down=mv(m.mlp.down),
                                             mid=mv(m.mlp.mid), b2=mv(m.mlp.b2))
    return replace(m, W=mv(m.W), x_mean=mv(m.x_mean), y_mean=mv(m.y_mean), mlp=mlp)


def slot_maps(m, keys):  # noqa: ANN001, ANN201
    d = {(x.target_layer, x.target_slot): x for x in m.layers}
    return {k: d[k] for k in keys}


def load_attn(path: Path, keys):  # noqa: ANN001, ANN201
    from kvt.maps.artifact import SlotMap

    m = SlotMap.load(path)
    out = slot_maps(m, keys)
    del m
    return out


def rows(data: dict, inp, j: int, n: int, dev: str):  # noqa: ANN001, ANN201
    for i in range(0, n, CH):
        idx = torch.arange(i, min(i + CH, n), device=dev)
        yield idx, R.make_x(data, [inp], idx)[0], data["res"][idx, j].float()


def cmd_stats(a) -> int:  # noqa: ANN001
    from kvt import paths

    dev = "cuda:0"
    torch.backends.cuda.matmul.allow_tf32 = False
    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    base, rk, bdig = R.base_map()
    tr, _, ntr, trids, slots, inputs = R.load_caps("train", a.group, dev)
    keys = [tuple(s) for s in slots]
    s2 = {k: on(v, dev) for k, v in slot_maps(base, keys).items()}
    del base
    log(f"group {a.group}: {keys[0]}..{keys[-1]}; train {ntr} rows ({len(trids)} docs); {time.time() - t0:.0f}s")
    rec: dict = {"group": a.group, "train_docs": trids, "train_rows": ntr, "clip": list(CLIP), "layers": {}}
    # ---- train pass: s2 k (and v for the side column) -> gamma, m_hat, mu_nat
    with torch.no_grad():
        for j, (l, s) in enumerate(keys):
            m = s2[(l, s)]
            acc = Acc(dev)
            for idx, X, res in rows(tr, inputs[j], j, ntr, dev):
                yb = m.apply(X[None], dtype=torch.bfloat16)[0].float()
                y = m.apply(X[None].float(), dtype=torch.float32)[0]
                acc.add(y, res + yb)
            sm = acc.summary()
            e = rec["layers"].setdefault(str(l), {})
            e[f"train_{s}"] = sm
            if s == "k":
                g = torch.tensor(sm["gamma_raw"]).clamp(*CLIP)
                e["gamma"] = [float(x) for x in g]
                e["m_hat"] = (acc.sy / acc.n).float().cpu().tolist()
                e["mu_nat"] = (acc.sn / acc.n).float().cpu().tolist()
                log(f"L{l}.k train: gamma_raw {[round(x, 3) for x in sm['gamma_raw']]} clip {e['gamma']} "
                    f"rms_c {[round(x, 3) for x in sm['rms_ratio_c']]} gain_var {[round(x, 3) for x in sm['gain_var']]}"
                    f" gain_var_c {[round(x, 3) for x in sm['gain_var_c']]}")
    del tr
    torch.cuda.empty_cache()
    # ---- select pass: s2 / s1 / rlin16g / rmlp16g on k and v, + kcg (k)
    es, _, nes, esids, slots_e, inputs_e = R.load_caps("es", a.group, dev)
    assert [tuple(s) for s in slots_e] == keys and inputs_e == inputs
    rec.update({"select_docs": esids, "select_rows": nes})
    maps = {"s2": s2, "s1": load_attn(S1_PATH, keys)}
    for name, k in OTHER.items():
        maps[name] = load_attn(paths.hot(paths.map_file_rel(PAIR, k)), keys)
    for name in ("s1", "rlin16g", "rmlp16g"):
        for k_ in keys:
            assert list(maps[name][k_].inputs) == list(s2[k_].inputs), (name, k_)
        maps[name] = {k_: on(v, dev) for k_, v in maps[name].items()}
    log(f"select: {nes} rows ({len(esids)} docs); maps loaded {time.time() - t0:.0f}s")
    with torch.no_grad():
        for j, (l, s) in enumerate(keys):
            e = rec["layers"][str(l)]
            accs = {name: Acc(dev) for name in maps}
            if s == "k":
                accs["kcg"] = Acc(dev)
                gam = torch.tensor(e["gamma"], device=dev).repeat_interleave(HD)
                mh = torch.tensor(e["m_hat"], device=dev).reshape(-1)
            for idx, X, res in rows(es, inputs[j], j, nes, dev):
                nat = res + s2[(l, s)].apply(X[None], dtype=torch.bfloat16)[0].float()
                Xf = X[None].float()
                for name, mm in maps.items():
                    y = mm[(l, s)].apply(Xf, dtype=torch.float32)[0]
                    accs[name].add(y, nat)
                    if name == "s2" and s == "k":
                        accs["kcg"].add(mh + gam * (y - mh), nat)
            for name, acc in accs.items():
                e[f"select_{s}_{name}"] = acc.summary()
            log(f"L{l}.{s} select rms_c " + " ".join(
                f"{n} {sum(e[f'select_{s}_{n}']['rms_ratio_c']) / H:.3f}" for n in accs) + " | cos_c " + " ".join(
                f"{n} {sum(e[f'select_{s}_{n}']['cos_c']) / H:.3f}" for n in accs))
    (OUT / f"stats_g{a.group}.json").write_text(json.dumps(rec))
    log(f"group {a.group} done in {time.time() - t0:.0f}s -> {OUT / f'stats_g{a.group}.json'}")
    return 0


def gains() -> dict:
    out = {}
    for g in (0, 1):
        d = json.loads((OUT / f"stats_g{g}.json").read_text())
        for l, e in d["layers"].items():
            out[int(l)] = {"gamma": e["gamma"], "m_hat": e["m_hat"], "mu_nat": e["mu_nat"]}
    assert sorted(out) == list(range(3, 64, 4)), sorted(out)
    return out


def fold(m, gamma, m_hat):  # noqa: ANN001, ANN201
    """W[:, head h] *= gamma_h; y_mean[head h] = gamma_h * y_mean_old + (1 - gamma_h) * m_hat_h (fp32)."""
    assert m.x_mean is None and m.mlp is None and m.d_out == H * HD
    g = torch.tensor(gamma, dtype=torch.float32).repeat_interleave(HD)
    mh = torch.tensor(m_hat, dtype=torch.float32).reshape(-1)
    y0 = torch.zeros(m.d_out) if m.y_mean is None else m.y_mean.float()
    return replace(m, W=(m.W.float() * g[None, :]).contiguous(), y_mean=(g * y0 + (1 - g) * mh).contiguous())


def cmd_write(a) -> int:  # noqa: ANN001
    from kvt import paths
    from kvt.config.keys import plain
    from kvt.fit import config_context, fit_inputs
    from kvt.maps.artifact import SlotMap
    from kvt.store import atomic

    ctx = config_context((PAIR,), (BASE, NEW))
    pair = ctx.pairs[PAIR]
    fb, fn = fit_inputs(ctx, PAIR, BASE), fit_inputs(ctx, PAIR, NEW)
    sg = fn.method.stage2.slot_gain
    assert sg is not None and sg.slot == "k" and sg.layers == "attn" and tuple(sg.clip) == CLIP, sg
    rkey = fn.run_key
    assert fb.run_key == "bde6c40991a72115" and rkey != fb.run_key
    base, _, bdig = R.base_map()
    G = gains()
    s1doc = json.loads((R.ROOT / "items.json").read_text())
    s2rec = json.loads(paths.hot(paths.map_record_rel(PAIR, fb.run_key)).read_text())
    assert s1doc["docs_sha"] == s2rec["docs_sha"] == fb.docs.sha, (s1doc["docs_sha"], s2rec["docs_sha"])
    layers = []
    for m in base.layers:
        if m.target_slot == "k" and m.target_layer in G:
            layers.append(fold(m, G[m.target_layer]["gamma"], G[m.target_layer]["m_hat"]))
        else:
            layers.append(m)
    new = replace(base, layers=tuple(layers))
    method = plain(fn.method)
    new = new.with_meta(run_key=rkey, map_name=NEW, method=method)
    digest = new.digest()
    t0 = time.time()
    new.save(paths.hot(paths.map_file_rel(PAIR, rkey)))
    back = SlotMap.load(paths.hot(paths.map_file_rel(PAIR, rkey)))
    assert back.digest() == digest
    same, changed = 0, 0
    for m0, m1 in zip(base.layers, back.layers):
        key = (m0.target_layer, m0.target_slot)
        assert key == (m1.target_layer, m1.target_slot)
        if m0.target_slot == "k" and m0.target_layer in G:
            ref = fold(m0, G[key[0]]["gamma"], G[key[0]]["m_hat"])
            assert torch.equal(m1.W, ref.W.to(m1.W.dtype)) and m1.y_mean is not None
            changed += 1
        else:
            assert set(m0.tensors()) == set(m1.tensors())
            assert all(torch.equal(m0.tensors()[k], m1.tensors()[k]) for k in m0.tensors()), key
            same += 1
    assert changed == 16
    commit = subprocess.run(["git", "-C", str(Path(__file__).resolve().parent), "rev-parse", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    record = dict(s2rec)
    record.update({
        "run_key": rkey, "map_name": NEW, "override": plain(pair.maps[NEW].override), "method": method,
        "digest": digest,
        "slot_gain": {
            "base": {"map": BASE, "run_key": fb.run_key, "digest": bdig},
            "rule": "centered_spread: y' = m_hat + gamma (y_hat - m_hat), gamma = sqrt(E|n - mu_n|^2 / "
                    "E|y_hat - m_hat|^2) per (layer, kv head), clipped; folded into W / y_mean",
            "clip": list(CLIP), "slot": "k", "layers": sorted(G),
            "docs": f"GENERIC generic-mix-v4-qwen3.8 stage-1 DocSet {s1doc['docs_sha']}: 200 train docs (fit), "
                    "32 select docs (report only); sink row dropped; row_frac 0.25 seed as R5g capture",
            "train_docs": [i["id"] for i in s1doc["items"] if i["split"] == "train"],
            "select_docs": [i["id"] for i in s1doc["items"] if i["split"] == "es"],
            "gamma": {str(l): G[l]["gamma"] for l in sorted(G)},
            "m_hat": {str(l): G[l]["m_hat"] for l in sorted(G)},
            "mu_nat": {str(l): G[l]["mu_nat"] for l in sorted(G)},
            "identical_other_slots": same, "inference_macs_added": 0},
        "provenance": {**s2rec.get("provenance", {}), "finished": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                       "script": "scripts/fixq_kgain.py", "commit": commit}})
    atomic.write_json_atomic(paths.hot(paths.map_record_rel(PAIR, rkey)), record)
    log(f"wrote {NEW} run key {rkey} digest {digest} in {time.time() - t0:.0f}s; {same} other slot maps "
        f"bit-identical to s2, {changed} k slots gained")
    # ---- check on select rows: written map == m_hat + gamma (y_hat - m_hat), mean == s2's mean (+ gain about it)
    dev = "cuda:0"
    worst = {"fp32": 0.0, "bf16": 0.0}
    for g in (0, 1):
        es, _, nes, _, slots, inputs = R.load_caps("es", g, dev)
        for j, (l, s) in enumerate(slots):
            if s != "k":
                continue
            m0 = on(base.layer(l, s), dev)
            m1 = on(back.layer(l, s), dev)
            gam = torch.tensor(G[l]["gamma"], device=dev).repeat_interleave(HD)
            mh = torch.tensor(G[l]["m_hat"], device=dev).reshape(-1)
            for idx, X, _ in rows(es, inputs[j], j, min(nes, 4 * CH), dev):
                y0 = m0.apply(X[None].float(), dtype=torch.float32)[0]
                ref = mh + gam * (y0 - mh)
                y1 = m1.apply(X[None].float(), dtype=torch.float32)[0]
                yb = m1.apply(X[None], dtype=torch.bfloat16)[0].float()
                sc = ref.abs().max()
                worst["fp32"] = max(worst["fp32"], float((y1 - ref).abs().max() / sc))
                worst["bf16"] = max(worst["bf16"], float((yb - ref).abs().max() / sc))
        del es
        torch.cuda.empty_cache()
    log(f"CHECK written map vs m_hat + gamma (y_hat - m_hat) on select rows: max |err| / max |ref| fp32 "
        f"{worst['fp32']:.2e}, bf16 apply {worst['bf16']:.2e}")
    record["slot_gain"]["check_select_rel_err"] = worst
    atomic.write_json_atomic(paths.hot(paths.map_record_rel(PAIR, rkey)), record)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("stats")
    s.add_argument("--group", type=int, required=True)
    sub.add_parser("write")
    a = ap.parse_args()
    return {"stats": cmd_stats, "write": cmd_write}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
